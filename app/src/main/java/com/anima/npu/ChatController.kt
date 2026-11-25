package com.anima.npu

import android.content.Context
import android.net.Uri
import android.graphics.Bitmap
import android.util.Log
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.launch
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.util.UUID
import kotlin.random.Random

/** What the chat is doing now. phase: idle, waiting (for a picture), loading (Ling), thinking, writing, tool. */
data class TurnState(val convId: String?, val phase: String, val partialText: String, val partialThinking: String)

/**
 * One chat turn: save the user's message, wait for the AI chip, let Ling answer (streamed), and run any draw_picture
 * calls by adding jobs to the picture queue, then let Ling say one more line about it.
 */
class ChatController(ctx: Context) {
    private val app = ctx.applicationContext
    private val store = ChatStore(File(app.filesDir, "chats"))
    private val client = ChatClient()
    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.Default)
    private val _state = MutableStateFlow(TurnState(null, "idle", "", ""))
    val state: StateFlow<TurnState> = _state
    /** Bumped whenever a conversation file changes, so screens reload it. */
    val changed = MutableStateFlow(0)
    @Volatile private var stopping = false

    fun store() = store
    fun busy() = _state.value.phase != "idle"

    /** Starts a turn; returns the conversation id (a new one when [convId] is null). */
    fun send(convId: String?, text: String, image: Bitmap?, thinking: Boolean): String {
        val id = convId ?: UUID.randomUUID().toString().take(12)
        val msgId = newId()
        val imageFile = image?.let { b ->
            val name = "$id-$msgId.png"
            File(store.dir(), name).outputStream().use { b.compress(Bitmap.CompressFormat.PNG, 100, it) }
            name
        }
        val prev = store.get(id)
        val title = prev?.title ?: text.lineSequence().first().take(40).ifBlank { "Picture" }
        save(Conversation(id, title, System.currentTimeMillis(), prev?.thinking ?: thinking,
            (prev?.msgs ?: emptyList()) + Msg.User(msgId, text, imageFile)))
        stopping = false
        _state.value = TurnState(id, "waiting", "", "")
        // started now, while the app is on screen: Android refuses it later from the background
        QueueService.kick(app)
        scope.launch { runCatching { turn(id) }.onFailure { e ->
            Log.e("ling", "turn failed", e)
            append(id, Msg.Assistant(newId(), "Something went wrong: ${e.message}", ""))
        }
            _state.value = TurnState(id, "idle", "", "")
        }
        return id
    }

    /** Stops the reply being written; what arrived so far is kept. */
    fun stop() { stopping = true }

    fun setThinking(convId: String, on: Boolean) {
        store.get(convId)?.let { save(it.copy(thinking = on)) }
    }

    private suspend fun turn(id: String) {
        // a picture already drawing finishes first (the gate puts the chat before the queue's next one)
        NpuGate.gate.withChat {
            if (!LocalLing.running()) {
                val first = !LocalLing.small(app) && LocalLing.expertSlots(app) > 0 && !File(LocalLing.expertFile(app).path + ".done").isFile
                _state.value = TurnState(id, if (first) "preparing" else "loading", "", "")
                // The picture models stay loaded after a picture (2.7 GB on the AI chip). With Ling's 4.5 GB on top,
                // a 12 GB phone ran out and Android closed the app while on screen: it cannot close Ling's server,
                // a program of its own, so it closes everything else (S25 Edge, 2026-10-09). No picture is drawing
                // here (the chat holds the chip), so they can go.
                if (smallMemory(app)) Engines.release()
                if (!LocalLing.start(app)) {
                    append(id, Msg.Assistant(newId(), "${LocalLing.name(app)} could not start: ${LocalLing.lastLog}", ""))
                    return@withChat
                }
            }
            var badInARow = 0
            var queued = false
            var called = false
            offered = false
            for (round in 0 until 3) {
                val c = store.get(id) ?: return@withChat
                val calls = runRound(id, c) ?: return@withChat
                if (calls.isEmpty()) break
                called = true
                if (round == 2) break  // two tool rounds per message at most
                val (ok, lastBad) = handleTools(id, calls)
                if (ok) { queued = true; badInARow = 0 } else badInARow++
                if (badInARow >= 2) {
                    append(id, Msg.Assistant(newId(), "I couldn't queue that picture: $lastBad", ""))
                    break
                }
                if (stopping) break
            }
            // the small model often answers "Sure, I can draw that!" and never asks for it: if the user asked for a
            // picture in so many words, offer the card anyway, with their own words as the description
            if (!called && !stopping && forgotToDraw(id)) queued = true
            // a card waits for the user: chat's last word points at it instead of the model's "on its way"
            if (offered) synchronized(lock) { store.get(id)?.let { c -> save(c.copy(msgs = settleOffer(c.msgs, ::newId))) } }
            if (queued) QueueService.kick(app)
        }
    }

    private data class Call(var id: String = "", var name: String = "", val args: StringBuilder = StringBuilder())

    /** Streams one reply. Returns its tool calls (empty when it just answered), or null when stopped or failed. */
    private suspend fun runRound(id: String, c: Conversation): List<Call>? {
        val text = StringBuilder()
        val thought = StringBuilder()
        val calls = sortedMapOf<Int, Call>()
        _state.value = TurnState(id, if (c.thinking) "thinking" else "writing", "", "")
        try {
            client.stream(buildMessages(c), JSONArray().put(JSONObject(DRAW_TOOL_JSON)), c.thinking, { stopping }) { e ->
                when (e) {
                    is Event.Thinking -> { thought.append(e.delta); _state.value = TurnState(id, "thinking", text.toString(), thought.toString()) }
                    is Event.Text -> { text.append(e.delta); _state.value = TurnState(id, "writing", text.toString(), thought.toString()) }
                    is Event.Tool -> {
                        val k = calls.getOrPut(e.index) { Call() }
                        e.id?.let { k.id = it }; e.name?.let { k.name = it }; k.args.append(e.argsDelta)
                        _state.value = TurnState(id, "tool", text.toString(), thought.toString())
                    }
                    Event.Done -> {}
                }
            }
        } catch (e: Exception) {
            append(id, Msg.Assistant(newId(), text.toString().ifBlank { "${LocalLing.name(app)} stopped answering: ${e.message}" }, thought.toString()))
            return null
        }
        if (text.isNotBlank() || thought.isNotBlank()) append(id, Msg.Assistant(newId(), text.toString().trim(), thought.toString().trim()))
        if (stopping) return null
        return calls.values.map { if (it.id.isEmpty()) it.also { k -> k.id = "call_" + newId() } else it }
    }

    /** Runs each draw_picture call. Returns (any queued, last error message). */
    private fun handleTools(id: String, calls: List<Call>): Pair<Boolean, String> {
        var ok = false
        var lastBad = ""
        val c = store.get(id) ?: return false to ""
        val target = newestPicture(c)
        // The models do not always set "edit": Ling wrote "Edit the attached picture: change the hair to black" with
        // edit off and drew a new picture from the words alone (S25 Edge, 2026-10-09). A picture attached to this
        // message, or the word "edit" in it, makes the call an edit of the newest picture whatever the model said.
        val said = c.msgs.lastOrNull { it is Msg.User } as Msg.User?
        val wantsEdit = said != null && (said.imageFile != null || Regex("\\bedit", RegexOption.IGNORE_CASE).containsMatchIn(said.text))
        val named = namedSettings(said?.text ?: "")
        val installed = installedPictureModels()
        for (k in calls) {
            append(id, Msg.ToolCall(newId(), k.id, k.name, k.args.toString()))
            val result = if (k.name != "draw_picture") JSONObject().put("error", "Unknown tool ${k.name}; use draw_picture.")
            else when (val r = checkDraw(
                    if (wantsEdit && target.first != null) runCatching { JSONObject(k.args.toString()).put("edit", true).toString() }
                        .getOrDefault(k.args.toString()) else k.args.toString(),
                    // which models are downloaded is planDraw's to judge
                    target.second, ModelStore.QWEN.installed(app) == "standard", setOf("anima", "qwen"))) {
                is ToolCheck.Ok -> when (val plan = planDraw(r.args.model, r.args.edit, named, installed)) {
                    is DrawPlan.Queue -> {
                        val jobs = enqueueFromChat(id, r.args.copy(model = plan.model), if (r.args.edit) target.first else null, plan.tier, plan.steps)
                        jobs.forEach { j -> append(id, Msg.Picture(newId(), j.id)) }
                        ok = true
                        JSONObject().put("queued", jobs.size).put("position", Queue.store.waitingCount())
                    }
                    is DrawPlan.Ask -> {
                        offered = true
                        append(id, choiceFor(r.args.prompt, r.args.size, r.args.count, plan))
                        ok = true
                        JSONObject().put("waiting", "A card under your reply lets the user pick the model, size and steps and tap Draw. " +
                            "Tell them so in one short sentence.")
                    }
                    is DrawPlan.Bad -> { lastBad = plan.message; JSONObject().put("error", plan.message) }
                }
                is ToolCheck.Bad -> { lastBad = r.message; JSONObject().put("error", r.message) }
            }
            append(id, Msg.ToolResult(newId(), k.id, result.toString()))
        }
        return ok to lastBad
    }

    /** A picture in the conversation: one the user attached (a file in the chat folder) or one a draw_picture made. */
    private sealed class Pic {
        data class Attached(val file: String) : Pic()
        data class Drawn(val uri: String) : Pic()
    }

    /**
     * What an edit changes: the newest picture in the conversation, whether the user attached it or the chat drew it,
     * so "make it night" works on the picture that just arrived without saving and attaching it. Pictures that failed
     * or were cancelled are passed over. Returns (picture, null) or (null, why there is none for the model to say).
     */
    private fun newestPicture(c: Conversation): Pair<Pic?, String?> {
        for (m in c.msgs.asReversed()) when (m) {
            is Msg.User -> if (m.imageFile != null) return Pic.Attached(m.imageFile) to null
            is Msg.Picture -> {
                val j = Queue.store.get(m.jobId) ?: continue
                when (j.state) {
                    JobState.DONE -> if (j.resultUri != null) return Pic.Drawn(j.resultUri) to null
                    JobState.WAITING, JobState.DRAWING -> return null to
                        "The newest picture is still being drawn; it can be edited once it has arrived. Tell the user."
                    else -> {}
                }
            }
            else -> {}
        }
        return null to "There is no picture in this chat to edit. Ask the user to attach one or to ask for a new picture."
    }

    /** The picture models on this phone, by the copy the queue draws with (phones without the AI chip have only the graphics-chip one). */
    private fun installedPictureModels() = ModelStore.PICTURE.filter { it.active(app).installed(app) != null }.map { it.id }.toSet()

    private fun choiceFor(prompt: String, shape: String, count: Int, p: DrawPlan.Ask) =
        Msg.Choice(newId(), prompt, shape, count, p.model, p.askModel, p.askSize, p.askSteps, p.tier, p.steps)

    /** After a turn with no draw_picture: queue or offer the picture the user plainly asked for. True when something was queued. */
    private fun forgotToDraw(id: String): Boolean {
        val said = store.get(id)?.msgs?.lastOrNull { it is Msg.User } as Msg.User? ?: return false
        if (said.imageFile != null || !wantsPicture(said.text)) return false   // edits need the model's instruction
        val words = pictureWords(said.text).ifEmpty { return false }
        val shape = when { Regex("""\b(portrait|tall)\b""", RegexOption.IGNORE_CASE).containsMatchIn(said.text) -> "portrait"
            Regex("""\b(landscape|wide)\b""", RegexOption.IGNORE_CASE).containsMatchIn(said.text) -> "landscape"; else -> "square" }
        return when (val plan = planDraw("anima", false, namedSettings(said.text), installedPictureModels())) {
            is DrawPlan.Queue -> {
                enqueueFromChat(id, DrawArgs(plan.model, words, shape, false, 1), null, plan.tier, plan.steps)
                    .forEach { j -> append(id, Msg.Picture(newId(), j.id)) }
                true
            }
            is DrawPlan.Ask -> { offered = true; append(id, choiceFor(words, shape, 1, plan)); false }
            is DrawPlan.Bad -> false
        }
    }

    /** The user tapped Draw on a card: queue it with their picks, and the card becomes the pictures. */
    fun drawChoice(convId: String, msgId: String, model: String, tier: Int, steps: Int) = synchronized(lock) {
        val c = store.get(convId) ?: return@synchronized
        val m = c.msgs.firstOrNull { it.id == msgId } as? Msg.Choice ?: return@synchronized
        val jobs = enqueueFromChat(convId, DrawArgs(model, m.prompt, m.shape, false, m.count), null, tier, steps)
        val pics = jobs.map { Msg.Picture(newId(), it.id) }
        save(c.copy(msgs = drawnChoice(c.msgs, msgId, pics), updated = System.currentTimeMillis()))
        QueueService.kick(app)
    }

    private fun enqueueFromChat(convId: String, a: DrawArgs, image: Pic?, tier: Int, steps: Int): List<Job> {
        val drawing = app.getSharedPreferences("anima", Context.MODE_PRIVATE).getString("qwenDrawing", "qwen") ?: "qwen"
        val shape = when (a.size) { "portrait" -> 1; "landscape" -> 2; else -> 0 }
        return (1..a.count).map {
            val jid = UUID.randomUUID().toString().take(12)
            // the picture to edit is copied beside the queue file, as the Create screen does
            val src = image?.let { p ->
                val dst = "$jid-src.png"
                val out = File(Queue.dir(app), dst)
                when (p) {
                    is Pic.Attached -> File(store.dir(), p.file).copyTo(out, overwrite = true)
                    // a finished picture lives in the phone's gallery; the drawer reads any picture format
                    is Pic.Drawn -> app.contentResolver.openInputStream(Uri.parse(p.uri))!!.use { i -> out.outputStream().use { i.copyTo(it) } }
                }
                dst
            }
            val j = Job(jid, System.currentTimeMillis(), a.model, if (drawing == "noctq") drawing else "qwen", a.prompt, Random.nextLong(0, 1_000_000_000),
                // steps and size are Anima's; the other models keep their own (0 = the usual count)
                if (a.model == "anima") steps else 0, if (a.model == "anima") tier else 0, shape, 1f, 0.5f, src, "chat:$convId")
            Queue.store.add(j)
            j
        }
    }

    private fun buildMessages(c: Conversation): JSONArray {
        val drawing = app.getSharedPreferences("anima", Context.MODE_PRIVATE).getString("qwenDrawing", "qwen")
        val a = JSONArray().put(JSONObject().put("role", "system")
            .put("content", systemPrompt(if (drawing == "noctq") "Noct Q" else "Qwen-Image")))
        for (m in c.msgs) when (m) {
            is Msg.User -> a.put(JSONObject().put("role", "user")
                .put("content", m.text + if (m.imageFile != null) "\n[the user attached a picture]" else ""))
            is Msg.Assistant -> if (m.text.isNotBlank()) a.put(JSONObject().put("role", "assistant").put("content", m.text))
            is Msg.ToolCall -> a.put(JSONObject().put("role", "assistant").put("content", "").put("tool_calls", JSONArray().put(
                JSONObject().put("id", m.callId).put("type", "function")
                    .put("function", JSONObject().put("name", m.name).put("arguments", m.argsJson)))))
            is Msg.ToolResult -> a.put(JSONObject().put("role", "tool").put("tool_call_id", m.callId).put("content", m.resultJson))
            is Msg.Picture, is Msg.Choice -> {}  // the tool's answer already says it was queued or offered
        }
        return a
    }

    /** This turn put a card up (set while a turn runs; one turn at a time). */
    @Volatile private var offered = false

    // a Draw tap and a reply can change the same conversation at once
    private val lock = Any()

    private fun append(id: String, m: Msg) = synchronized(lock) {
        val c = store.get(id) ?: return@synchronized
        save(c.copy(msgs = c.msgs + m, updated = System.currentTimeMillis()))
    }

    private fun save(c: Conversation) { store.save(c); changed.value++ }

    private fun newId() = UUID.randomUUID().toString().take(8)
}

/** Phones under 14 GB cannot hold Ling and the picture models at once. */
fun smallMemory(ctx: Context): Boolean {
    val mi = android.app.ActivityManager.MemoryInfo()
    (ctx.getSystemService(Context.ACTIVITY_SERVICE) as android.app.ActivityManager).getMemoryInfo(mi)
    return mi.totalMem < 14L * 1024 * 1024 * 1024
}

/** One chat for the whole app, so a reply keeps going when the screen is rebuilt or left. */
object Chat {
    @Volatile private var c: ChatController? = null
    fun get(ctx: Context): ChatController = c ?: synchronized(this) { c ?: ChatController(ctx).also { c = it } }
    fun busy() = c?.busy() == true
}
