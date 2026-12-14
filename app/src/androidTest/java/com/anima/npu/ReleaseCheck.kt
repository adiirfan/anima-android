package com.anima.npu

import android.app.Activity
import android.app.ActivityOptions
import android.hardware.display.DisplayManager
import android.view.Display
import android.view.accessibility.AccessibilityNodeInfo
import android.app.Instrumentation
import android.content.Context
import android.content.Intent
import android.graphics.BitmapFactory
import android.net.Uri
import android.util.Log
import androidx.test.core.app.ActivityScenario
import androidx.test.espresso.intent.Intents
import androidx.test.espresso.intent.Intents.intending
import androidx.test.espresso.intent.matcher.IntentMatchers.isInternal
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import androidx.test.uiautomator.By
import androidx.test.uiautomator.Direction
import androidx.test.uiautomator.BySelector
import androidx.test.uiautomator.UiDevice
import androidx.test.uiautomator.UiObject2
import androidx.test.uiautomator.Until
import org.hamcrest.Matchers.not
import org.junit.AfterClass
import org.junit.Before
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.BeforeClass
import org.junit.FixMethodOrder
import org.junit.Test
import org.junit.runner.RunWith
import org.junit.runners.MethodSorters
import java.io.File

/**
 * The on-phone release check: it opens the real app and taps through it the way a person would, with whatever models
 * this phone has downloaded. tools/release-check.sh runs it; tools/publish-app.sh refuses to publish without a pass.
 *
 * Everything it adds (pictures, queue jobs, chats, settings) is removed again at the end, pass or fail. The photo
 * picker is never opened: the app is handed one of the check's own pictures, so no private photo shows on screen.
 */
@RunWith(AndroidJUnit4::class)
@FixMethodOrder(MethodSorters.NAME_ASCENDING)
class ReleaseCheck {
    companion object {
        private const val TAG = "ReleaseCheck"
        private val ctx: Context get() = InstrumentationRegistry.getInstrumentation().targetContext
        private val device: UiDevice get() = UiDevice.getInstance(InstrumentationRegistry.getInstrumentation())
        private var scenario: ActivityScenario<MainActivity>? = null

        // what was there before, so the check removes exactly what it added
        private var prefsBefore: Map<String, *> = emptyMap<String, Any>()
        private var lookBefore = ThemeMode.PHONE
        private var styleBefore = AppStyle.PAPER
        private var galleryBefore = emptySet<String>()
        private var jobsBefore = emptySet<String>()
        private var chatsBefore = emptySet<String>()

        /** A picture this check drew, for the models that change a picture. */
        private var ownPicture: Uri? = null

        private fun prefs() = ctx.getSharedPreferences("anima", Context.MODE_PRIVATE)
        private fun chats() = ChatStore(File(ctx.filesDir, "chats"))

        @BeforeClass @JvmStatic fun start() {
            prefsBefore = prefs().all.toMap()
            lookBefore = Look.mode
            styleBefore = Look.style
            // the checks read Paper's controls (a chosen model shows "name  ▾"; Holo's spinner has no mark); the phone's
            // own style comes back in cleanUp, and g2_holoStyleSwitches covers Holo
            Look.setStyle(ctx, AppStyle.PAPER)
            galleryBefore = Gallery.list(ctx).map { it.uri.toString() }.toSet()
            chatsBefore = chats().list().map { it.id }.toSet()
            Queue.init(ctx)
            jobsBefore = Queue.store.all().map { it.id }.toSet()
            assertEquals("the queue must be empty before the check (something is drawing)", 0, Queue.store.waitingCount())
        }

        @AfterClass @JvmStatic fun cleanUp() {
            // -e keep 1: leave the pictures in the gallery to look at
            if (InstrumentationRegistry.getArguments().getString("keep") == null)
                runCatching { Gallery.deleteMany(ctx, Gallery.list(ctx).filter { it.uri.toString() !in galleryBefore }) }
            runCatching { Queue.store.remove(Queue.store.all().map { it.id }.toSet() - jobsBefore) }
            runCatching { chats().list().map { it.id }.filter { it !in chatsBefore }.forEach { chats().delete(it) } }
            runCatching { Look.set(ctx, lookBefore) }
            runCatching { Look.setStyle(ctx, styleBefore) }
            val e = prefs().edit().clear()
            for ((k, v) in prefsBefore) when (v) {
                is String -> e.putString(k, v); is Int -> e.putInt(k, v); is Long -> e.putLong(k, v)
                is Boolean -> e.putBoolean(k, v); is Float -> e.putFloat(k, v)
                is Set<*> -> e.putStringSet(k, v.filterIsInstance<String>().toSet())
            }
            e.commit()
            runCatching { scenario?.close() }
        }
    }

    private fun log(s: String) = Log.i(TAG, s)

    /** The test runner closes every screen between checks, so each check opens the app again. */
    @Before fun openApp() {
        runCatching { scenario?.close() }
        // a Fold has two screens and only one is on: open the app on that one, where it can be seen and tapped
        val on = (ctx.getSystemService(Context.DISPLAY_SERVICE) as DisplayManager).displays
            .firstOrNull { it.state == Display.STATE_ON } ?: error("no screen is on: wake the phone")
        val launch = Intent(ctx, MainActivity::class.java).addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
        scenario = ActivityScenario.launch(launch, ActivityOptions.makeBasic().setLaunchDisplayId(on.displayId).toBundle())
    }

    // ---- finding things on screen ----

    /** Looks for [sel] for up to [ms], reading the screen fresh each time (the stored copy can lag behind the app). */
    private fun waitFor(sel: BySelector, ms: Long = 10_000): UiObject2? = poll(ms) { fresh(); device.findObject(sel) }

    private fun fresh() {
        if (android.os.Build.VERSION.SDK_INT >= 34) runCatching { InstrumentationRegistry.getInstrumentation().uiAutomation.clearCache() }
    }

    private fun need(sel: BySelector, what: String, ms: Long = 10_000): UiObject2 =
        settled(sel, waitFor(sel, ms) ?: fail("not on screen: $what"))

    /**
     * Waits until [obj] stops moving (a page still scrolling, a card sliding in) and returns it fresh: a tap on a
     * moving page only stops the scroll, as it does for a person.
     */
    private fun settled(sel: BySelector, obj: UiObject2): UiObject2 {
        var last = runCatching { obj.visibleBounds }.getOrNull()
        repeat(20) {
            Thread.sleep(250)
            fresh()
            val now = device.findObject(sel) ?: return obj
            val b = runCatching { now.visibleBounds }.getOrNull()
            if (b != null && b == last) return now
            last = b
        }
        return device.findObject(sel) ?: obj
    }

    /** Fails, keeping what was on screen in Android/data/com.anima.npu/files/release-check-screen.xml. */
    private fun fail(why: String): Nothing {
        runCatching { File(ctx.getExternalFilesDir(null), "release-check-screen.xml").outputStream().use { device.dumpWindowHierarchy(it) } }
        error(why)
    }

    /** Finds something that may be further down a scrolling page: scrolls down, then back up, until it shows. */
    private fun scrollTo(sel: BySelector, what: String): UiObject2 {
        waitFor(sel, 2_000)?.let { return settled(sel, it) }
        // swipe inside the page's own scrolling area: the phone's screen size can be the other screen's on a Fold
        for (dir in listOf(Direction.DOWN, Direction.UP)) repeat(10) {
            swipePage(dir)
            waitFor(sel, 600)?.let { return settled(sel, it) }
        }
        fail("not on screen, even after scrolling: $what")
    }

    /** Scrolls the page back to its top, where the model menu is. */
    private fun toTop() {
        repeat(4) { swipePage(Direction.UP) }
        device.waitForIdle()
    }

    /**
     * One page of scrolling in the largest scrolling area of the app's window; DOWN shows what is further down.
     * It asks the page to scroll (as a screen reader does) instead of swiping: a Fold's two screens make swipe
     * positions unreliable.
     */
    private fun swipePage(dir: Direction) {
        val ua = InstrumentationRegistry.getInstrumentation().uiAutomation
        val roots = ua.windows.filter { it.root?.packageName == ctx.packageName }.mapNotNull { it.root }
        var best: AccessibilityNodeInfo? = null
        var bestH = -1
        val r = android.graphics.Rect()
        fun walk(n: AccessibilityNodeInfo) {
            if (n.isScrollable) { n.getBoundsInScreen(r); if (r.height() > bestH) { best = n; bestH = r.height() } }
            for (k in 0 until n.childCount) n.getChild(k)?.let { walk(it) }
        }
        roots.forEach { walk(it) }
        // older Androids (the XZ3's 10) list no windows to a check that did not ask for them: use the active one
        if (best == null) ua.rootInActiveWindow?.let { walk(it) }
        val done = best?.performAction(if (dir == Direction.DOWN) AccessibilityNodeInfo.ACTION_SCROLL_FORWARD else AccessibilityNodeInfo.ACTION_SCROLL_BACKWARD) ?: false
        // when that finds nothing or is refused, drag the scrolling area itself, as a finger would
        if (!done) runCatching { device.findObject(By.scrollable(true))?.scroll(dir, 0.6f) }
        device.waitForIdle()
        Thread.sleep(300)
    }

    /**
     * Fails when a piece of text on screen has been squeezed into a narrow, tall column (a long neighbour in its row
     * took the width: "Change" one letter a line, "Steps, seed and memory" one word a line). Text at least 4
     * characters long, three lines tall or more, in a column narrower than a third of the screen and half again as tall as wide (the squeezed title
     * was 4 lines in a fifth of the width: twice as tall as wide was too loose to see it).
     */
    private fun noSqueezedText(where: String) {
        val line = (18 * ctx.resources.displayMetrics.scaledDensity).toInt()
        for (t in device.findObjects(By.clazz("android.widget.TextView"))) {
            val text = runCatching { t.text }.getOrNull()?.trim() ?: continue
            if (text.length < 4) continue
            val b = runCatching { t.visibleBounds }.getOrNull() ?: continue
            // cut off by the screen's edge while scrolling is not squeezed: only whole pieces of text count
            if (b.top <= 0 || b.bottom >= device.displayHeight - 1) continue
            // and clearly taller than wide: a short button ("See all") has a tall tap area but is not a column
            if (b.height() >= 3 * line && b.width() < device.displayWidth / 3 && b.height() * 2 > b.width() * 3) fail("$where: \"${text.take(40)}\" is squeezed into a ${b.width()} x ${b.height()} column")
        }
    }

    /** Scrolls a whole page from the top to the bottom, checking every screenful for squeezed text. */
    private fun checkWholePage(where: String) {
        toTop()
        var last = ""
        repeat(15) {
            noSqueezedText(where)
            val now = device.findObjects(By.clazz("android.widget.TextView")).joinToString("|") { runCatching { it.text }.getOrDefault("") }
            if (now == last) return
            last = now
            swipePage(Direction.DOWN)
        }
    }

    /** Opens the Create page's model menu (from the top of the page), retrying a tap that landed mid-scroll. */
    private fun openMenu() {
        toTop()
        Thread.sleep(800)   // let the scroll settle, or the tap only stops it
        repeat(3) {
            need(By.res("model-menu"), "the model menu").click()
            val open = poll(3_000) { device.findObjects(By.textStartsWith(menu.first().name)).any { !it.text.endsWith("▾") }
                || device.findObjects(By.textStartsWith(menu.last().name)).any { !it.text.endsWith("▾") } }
            if (open == true) return
        }
        fail("the model menu does not open")
    }

    /** Opens a page from the side strip (unfolded) or the side menu (narrow screens). */
    private fun go(page: String) {
        // wait for the page to be drawn: either the side strip's button or the menu button shows
        poll(10_000) { device.findObject(By.res("nav-$page")) ?: device.findObject(By.desc("Menu")) }
        val strip = device.hasObject(By.res("nav-$page"))   // unfolded: the buttons are always there
        repeat(3) {
            if (!strip) {
                device.findObject(By.desc("Menu"))?.click()
                need(By.res("nav-$page"), "the $page button")
                Thread.sleep(600)   // let the menu finish sliding in, or the tap misses
            }
            need(By.res("nav-$page"), "the $page button").click()
            device.waitForIdle()
            Thread.sleep(400)
            // narrow screens: the menu closes once the page opens
            if (strip || poll(3_000) { !device.hasObject(By.res("nav-$page")) } == true) return
        }
        fail("the $page page does not open")
    }

    /** Picks a model from the Create menu by the name it shows. */
    private fun pickModel(name: String) {
        openMenu()
        val row = device.wait(Until.findObjects(By.textStartsWith(name)), 5_000)?.firstOrNull { !it.text.endsWith("▾") }
            ?: error("\"$name\" is not in the model menu")
        row.click()
        need(By.text(java.util.regex.Pattern.compile(java.util.regex.Pattern.quote(name) + ".*▾")), "\"$name\" chosen in the model menu")
    }

    private fun setPrompt(text: String) {
        val box = scrollTo(By.res("prompt"), "the prompt box")
        box.text = text
    }

    /** Taps a button that opens the photo picker, handing the app [uri] instead, so the picker never shows. */
    private fun choosePicture(button: BySelector, uri: Uri) {
        Intents.init()
        try {
            intending(not(isInternal())).respondWith(Instrumentation.ActivityResult(Activity.RESULT_OK, Intent().setData(uri)))
            scrollTo(button, "the picture button").click()
            need(By.text("Change"), "the chosen picture")
        } finally { Intents.release() }
    }

    // ---- drawing ----

    private fun newJobs() = Queue.store.all().filter { it.id !in jobsBefore }

    /** Waits for the next job of [model] added after [before] to finish, and checks it really made a picture. */
    private var fallbacksSeen = GpuEngine.vulkanFallbacks

    private fun waitForJob(model: String, before: Set<String>, minutes: Int): Job {
        val t0 = System.currentTimeMillis()
        // the graphics chip is far slower than the AI chip (Fibo took 17 min for 10 steps on the Fold)
        // MOSS Base draws 30 steps, each twice with guidance on (about 12 min for one picture on the Fold)
        val base = if (model == "moss-base") minutes * 5 / 2 else minutes
        val limit = (if (GpuEngine.usesGpu(ctx, model)) base * 3 else base) * 60_000L
        var job: Job? = null
        while (System.currentTimeMillis() - t0 < limit) {
            job = Queue.store.all().firstOrNull { it.id !in before && it.model == model }
            if (job != null && (job.state == JobState.DONE || job.state == JobState.FAILED || job.state == JobState.CANCELLED)) break
            Thread.sleep(2_000)
        }
        assertNotNull("$model: no job reached the queue", job)
        assertEquals("$model: ${job!!.error}", JobState.DONE, job.state)
        val uri = Uri.parse(job.resultUri ?: error("$model: done without a picture"))
        checkNotBlank(model, uri)
        // Vulkan chosen in Settings: a drawing OpenCL finished after Vulkan gave up is a fault, even though a picture came out
        val fell = GpuEngine.vulkanFallbacks != fallbacksSeen
        fallbacksSeen = GpuEngine.vulkanFallbacks
        if (fell && GpuEngine.engineChoice(ctx) == 2 && GpuEngine.usesGpu(ctx, model))
            fail("$model: Vulkan gave up and OpenCL drew it (${job.ms / 1000} s): ${GpuEngine.lastFallback?.takeLast(200)}")
        log("$model: done in ${job.ms / 1000} s")
        return job
    }

    /** A picture that came out flat (all black, all one colour) counts as a failure; a clip must have some size. */
    private fun checkNotBlank(model: String, uri: Uri) {
        val r = ctx.contentResolver
        val size = r.openFileDescriptor(uri, "r")!!.use { it.statSize }
        assertTrue("$model: the saved file is only $size bytes", size > 20_000)
        val bmp = r.openInputStream(uri)!!.use { BitmapFactory.decodeStream(it) } ?: return   // clips are checked by size
        val px = IntArray(64 * 64)
        android.graphics.Bitmap.createScaledBitmap(bmp, 64, 64, true).getPixels(px, 0, 64, 0, 0, 64, 64)
        val lum = px.map { ((it shr 16 and 255) * 3 + (it shr 8 and 255) * 6 + (it and 255)) / 10.0 }
        val mean = lum.average()
        val spread = Math.sqrt(lum.sumOf { (it - mean) * (it - mean) } / lum.size)
        assertTrue("$model: the picture is flat (spread %.1f)".format(spread), spread > 6)
    }

    /** Taps Draw with the current settings and waits for the picture. */
    private fun draw(model: String, minutes: Int): Job {
        val before = Queue.store.all().map { it.id }.toSet()
        scrollTo(By.text("Draw"), "the Draw button").click()
        if (poll(15_000) { Queue.store.all().any { it.id !in before } } != true) fail("$model: Draw added nothing to the queue")
        val job = waitForJob(model, before, minutes)
        scrollTo(By.textStartsWith("Done in"), "the finished picture on the Create page")
        return job
    }

    /** -e models klein,wan limits the per-model checks to those models (a quick round on the phone). */
    private val onlyModels = InstrumentationRegistry.getArguments().getString("models")?.split(",")?.map { it.trim() }?.toSet()
    private fun installed(id: String) = (onlyModels == null || id in onlyModels) &&
        ModelStore.byId(id).let { it.offered && it.active(ctx).installed(ctx) != null }

    private val menu by lazy { createChoices(File(ModelStore.QWEN.modelDir(ctx), "$NOCTQ_DIR/sp31.bin").isFile) }

    // ---- the checks, in order ----

    @Test fun a_everyPageOpens() {
        go("Create"); need(By.res("model-menu"), "the Create page")
        go("Chat"); waitFor(By.res("message")) ?: need(By.textContains("ownload"), "the Chat page")
        go("Gallery"); need(By.text("Gallery"), "the Gallery page")
        go("Queue"); need(By.text("Queue"), "the Queue page")
        assertTrue("the Queue page did not open", poll(5_000) { device.findObject(By.res("model-menu")) == null } == true)
        device.pressBack()   // Back leaves the queue for the page under it, not the app
        need(By.res("model-menu"), "the Create page after Back on the Queue page")
        go("Settings"); need(By.text("Model management"), "the Settings page")
        checkWholePage("Settings")
        go("Gallery"); checkWholePage("Gallery")
        go("Queue"); checkWholePage("Queue")
        device.pressBack()   // the Queue page has no menu button of its own: Back leads off it
        go("Create"); checkWholePage("Create")
    }

    @Test fun b_everyModelIsInTheMenu() {
        go("Create")
        openMenu()
        for (c in menu) assertNotNull("\"${c.name}\" is missing from the model menu", waitFor(By.textStartsWith(c.name), 3_000))
        device.pressBack()
        for (c in menu) {
            val st = ModelStore.byId(c.id)
            if (!st.offered) continue
            pickModel(c.name)
            if (!installed(c.id)) need(By.text("Download…"), "the Download button for ${c.name}")
            else if (c.id !in NEEDS_PICTURE) scrollTo(By.text("Draw"), "the Draw button for ${c.name}")
            // every model's page, with its steps settings open too, has no squeezed text
            if (installed(c.id)) {
                scrollTo(By.desc(java.util.regex.Pattern.compile("(Show|Hide) steps settings")), "the steps row for ${c.name}")
                device.findObject(By.desc("Show steps settings"))?.click()
                device.waitForIdle()
            }
            checkWholePage("Create with ${c.name}")
            // a chosen sampler and schedule make the row's summary long ("8 steps · euler_ancestral · simple"): that
            // squeezed the title, so the page is checked that way too, then put back
            if (installed(c.id) && !DrawSettings.fixedSteps(ctx, c.id)) {
                setSampling("euler_ancestral", "simple")
                checkWholePage("Create with ${c.name}, sampler chosen")
                scrollTo(By.text("Usual"), "the Usual button").click()
                scrollTo(By.textContains("(usual)"), "the usual sampler back")   // the page was left at its bottom
            }
        }
    }

    @Test fun c_everyModelDrawsFromWords() {
        go("Create")
        val prompts = mapOf(
            "anima" to "masterpiece, best quality, safe, 1girl, solo, smile, cherry blossoms, outdoors",
            "klein" to "a cozy coffee shop with plants and warm light, film photo, safe",
            "krea" to "a red fox sitting in fresh snow, morning light, photo, safe",
            "qwen" to "A lighthouse on a rocky cliff at sunset, safe.",
            "moss" to "A small wooden boat on a calm lake at dawn, safe.",
        )
        for (c in menu) {
            if (c.id in NEEDS_PICTURE || !installed(c.id)) continue
            log("drawing with ${c.name}")
            pickModel(c.name)
            setPrompt(prompts[c.id] ?: "a quiet mountain village at dawn, safe")
            val job = draw(c.id, minutes = 10)
            if (ownPicture == null && job.width == job.height) ownPicture = Uri.parse(job.resultUri)
        }
    }

    /** Opens "Steps, seed and memory" and sets [sampler], [scheduler] and a step count other than the usual
     *  (the slider tapped near its start: about 5). Returns the step count the page then shows. */
    private fun setSampling(sampler: String, scheduler: String, avoid: Int = -1): Int {
        // open the panel only when it is closed (a tap on its row closes an open one whose slider is off screen)
        scrollTo(By.text("Steps, seed and memory"), "the steps row")
        if (device.hasObject(By.desc("Show steps settings"))) need(By.text("Steps, seed and memory"), "the steps row").click()
        val slider = scrollTo(By.res("steps-slider"), "the steps slider")
        val b = slider.visibleBounds
        device.click(b.left + (b.width() * 0.09).toInt(), b.centerY())
        Thread.sleep(400)
        var steps = Regex("Steps: (\\d+)").find(need(By.textStartsWith("Steps: "), "the step count").text)!!.groupValues[1].toInt()
        if (steps == avoid) {   // landed on the model's own count (Fibo's is 4 or 5): a bit further along
            device.click(b.left + (b.width() * 0.2).toInt(), b.centerY())
            Thread.sleep(400)
            steps = Regex("Steps: (\\d+)").find(need(By.textStartsWith("Steps: "), "the step count").text)!!.groupValues[1].toInt()
        }
        scrollTo(By.res("sampler-menu"), "the sampler menu").click()
        need(By.text(sampler), "$sampler in the sampler menu").click()
        scrollTo(By.res("scheduler-menu"), "the schedule menu").click()
        need(By.text(scheduler), "$scheduler in the schedule menu").click()
        need(By.text("$sampler  ▾"), "$sampler chosen")
        return steps
    }

    // Every model that draws from words also draws with a sampler, schedule and step count of the user's choosing
    // (a sampler that adds fresh noise, and a step count other than the model's usual one), and the job and the
    // gallery record them. Wan and Fibo (they need a picture) are not covered here.
    @Test fun cb_everyModelTakesOtherSettings() {
        go("Create")
        for (c in menu) {
            if (c.id in NEEDS_PICTURE || !installed(c.id)) continue
            if (DrawSettings.fixedSteps(ctx, c.id)) { log("${c.name}: this download only has its own steps"); continue }
            log("drawing with ${c.name}: euler_ancestral, simple, other steps")
            pickModel(c.name)
            setPrompt("a quiet mountain village at dawn, safe")
            val steps = setSampling("euler_ancestral", "simple", avoid = DrawSettings.usual(ctx, c.id).steps)
            if (c.id != "anima" && steps == DrawSettings.usual(ctx, c.id).steps) fail("${c.name}: the slider did not change the steps")
            val job = draw(c.id, minutes = 10)
            assertEquals("${c.name}: the job's sampler", "euler_ancestral", job.sampler)
            assertEquals("${c.name}: the job's schedule", "simple", job.scheduler)
            assertEquals("${c.name}: the job's steps", steps, job.steps)
            val e = Gallery.list(ctx).firstOrNull { it.uri.toString() == job.resultUri } ?: fail("${c.name}: not in the gallery")
            assertEquals("${c.name}: steps in the gallery", steps, e.steps)
            assertEquals("${c.name}: sampler in the gallery", "euler_ancestral", e.sampler)
            scrollTo(By.text("Usual"), "the Usual button").click()
            scrollTo(By.textContains("(usual)"), "the usual sampler back")   // its row can move off the top once the note row goes
        }
    }

    /** Opens "Steps, seed and memory" when it is closed. */
    private fun openStepsPanel() {
        scrollTo(By.text("Steps, seed and memory"), "the steps row")
        if (device.hasObject(By.desc("Show steps settings"))) need(By.text("Steps, seed and memory"), "the steps row").click()
    }

    // The MOSS models show a negative prompt box and a guidance slider, and the job carries both; a model without
    // guidance (Anima) shows neither. MOSS on the graphics chip has no guidance yet and is skipped.
    @Test fun ce_mossGuidanceAndNegative() {
        go("Create")
        if (installed("anima")) {
            pickModel("Anima")
            openStepsPanel()
            // every model has guidance on the AI chip; the graphics-chip copies have none yet
            if (GpuEngine.usesGpu(ctx, "anima")) {
                scrollTo(By.res("steps-slider"), "the steps slider")
                assertTrue("Anima on the graphics chip shows no negative prompt", !device.hasObject(By.res("negative")))
                assertTrue("Anima on the graphics chip shows no guidance slider", !device.hasObject(By.res("guidance")))
            } else {
                scrollTo(By.res("guidance"), "Anima's guidance slider")
                scrollTo(By.res("negative"), "Anima's negative prompt box")
            }
        }
        for (id in listOf("moss", "moss-base")) {
            if (!installed(id) || GpuEngine.usesGpu(ctx, id)) continue
            val c = menu.first { it.id == id }
            log("${c.name}: guidance and a negative prompt")
            pickModel(c.name)
            setPrompt("A hand-painted shop sign reading OPEN above a small bakery door, safe.")
            scrollTo(By.res("negative"), "the negative prompt box").text = "blurry, extra text"
            openStepsPanel()
            val slider = scrollTo(By.res("guidance"), "the guidance slider")
            val b = slider.visibleBounds
            device.click(b.left + b.width() / 2, b.centerY())
            Thread.sleep(400)
            val g = Regex("Guidance: ([0-9.]+)").find(need(By.textStartsWith("Guidance: "), "the guidance value").text)!!.groupValues[1].toFloat()
            assertTrue("${c.name}: guidance above 1 after the tap ($g)", g > 1f)
            val job = draw(id, minutes = 10)   // waitForJob gives MOSS Base its longer time
            assertEquals("${c.name}: the job's guidance", g, job.guidance, 0.05f)
            assertEquals("${c.name}: the job's negative prompt", "blurry, extra text", job.negative)
            scrollTo(By.text("Usual"), "the Usual button").click()
            need(By.textStartsWith("Guidance: ${"%.1f".format(guidanceSpec(id, false)!!.usual)}"), "the usual guidance back")
        }
    }

    /** A picture the check drew itself (never one of the phone owner's), drawn now with Anima when the drawing
     *  test did not run first. */
    private fun picture(): Uri? {
        ownPicture?.let { return it }
        if (!installed("anima")) { log("no picture drawn on this phone: nothing to change"); return null }
        pickModel("Anima")
        setPrompt("masterpiece, best quality, safe, 1girl, solo, silver hair, cherry blossoms, outdoors")
        Upscaler.setAuto(ctx, false)
        return Uri.parse(draw("anima", minutes = 5).resultUri).also { ownPicture = it }
    }

    @Test fun d_picturesCanBeChangedAndAnimated() {
        go("Create")
        val pic = picture() ?: return
        for (c in menu) {
            if (!installed(c.id)) continue
            val edits = c.id in NEEDS_PICTURE || c.id == "klein" || (c.id == "qwen" && ModelStore.QWEN.installed(ctx) != "small" && !GpuEngine.useForQwen(ctx))
            if (!edits) continue
            log("changing a picture with ${c.name}")
            pickModel(c.name)
            setPrompt(if (c.id == "wan") "The light shifts slowly and the leaves move in a breeze." else "Make it night with a starry sky, safe")
            choosePicture(By.text(if (device.hasObject(By.text("Change"))) "Change" else "Choose picture"), pic)
            if (c.id == "wan") {
                val before = Queue.store.all().map { it.id }.toSet()
                scrollTo(By.text("Draw"), "the Draw button").click()
                waitForJob("wan", before, minutes = 15)
            } else draw(c.id, minutes = 10)
            scrollTo(By.text("Remove"), "the Remove button").click()
        }
    }

    // Wan and Fibo (they start from a picture) also draw with a sampler, schedule and step count of the user's
    // choosing, recorded in the job and the gallery
    @Test fun db_pictureModelsTakeOtherSettings() {
        go("Create")
        val pic = picture() ?: return
        for (id in listOf("fibo", "wan")) {
            val c = menu.firstOrNull { it.id == id } ?: continue
            if (!installed(id)) continue
            if (DrawSettings.fixedSteps(ctx, id)) { log("${c.name}: this download only has its own steps"); continue }
            log("${c.name} from a picture: euler_ancestral, simple, other steps")
            pickModel(c.name)
            setPrompt(if (id == "wan") "The light shifts slowly and the leaves move in a breeze." else "Make it night with a starry sky, safe")
            choosePicture(By.text(if (device.hasObject(By.text("Change"))) "Change" else "Choose picture"), pic)
            val steps = setSampling("euler_ancestral", "simple", avoid = DrawSettings.usual(ctx, id).steps)
            if (steps == DrawSettings.usual(ctx, id).steps) fail("${c.name}: the slider did not change the steps")
            val job = if (id == "wan") {
                val before = Queue.store.all().map { it.id }.toSet()
                scrollTo(By.text("Draw"), "the Draw button").click()
                waitForJob("wan", before, minutes = 15)
            } else draw(id, minutes = 10)
            assertEquals("${c.name}: the job's sampler", "euler_ancestral", job.sampler)
            assertEquals("${c.name}: the job's schedule", "simple", job.scheduler)
            assertEquals("${c.name}: the job's steps", steps, job.steps)
            val e = Gallery.list(ctx).firstOrNull { it.uri.toString() == job.resultUri } ?: fail("${c.name}: not in the gallery")
            assertEquals("${c.name}: steps in the gallery", steps, e.steps)
            assertEquals("${c.name}: sampler in the gallery", "euler_ancestral", e.sampler)
            scrollTo(By.text("Usual"), "the Usual button").click()
            scrollTo(By.textContains("(usual)"), "the usual sampler back")   // its row can move off the top once the note row goes
            scrollTo(By.text("Remove"), "the Remove button").click()
        }
    }

    /** A small made-up LoRA (rank 2) for [spec] in kohya names: block 0 of two of its layers (from layer [first]),
     *  written to [f]. */
    private fun tinyLora(f: File, seed: Long, spec: ModelSpec, first: Int) {
        val rnd = java.util.Random(seed)
        val head = org.json.JSONObject(); val data = java.io.ByteArrayOutputStream()
        var off = 0L
        fun put(name: String, rows: Int, cols: Int) {
            val b = java.nio.ByteBuffer.allocate(rows * cols * 4).order(java.nio.ByteOrder.LITTLE_ENDIAN)
            repeat(rows * cols) { b.putFloat((rnd.nextGaussian() * 0.02).toFloat()) }
            data.write(b.array())
            head.put(name, org.json.JSONObject().put("dtype", "F32").put("shape", org.json.JSONArray(listOf(rows, cols)))
                .put("data_offsets", org.json.JSONArray(listOf(off, off + rows * cols * 4L))))
            off += rows * cols * 4L
        }
        for (l in spec.layers.drop(first).take(2)) {
            val p = "lora_unet_" + l.path.replace("{i}", "0").replace('.', '_')
            put("$p.lora_down.weight", 2, l.inputs)
            put("$p.lora_up.weight", l.outputs, 2)
        }
        val hb = head.toString().toByteArray()
        f.outputStream().use { o ->
            o.write(java.nio.ByteBuffer.allocate(8).order(java.nio.ByteOrder.LITTLE_ENDIAN).putLong(hb.size.toLong()).array())
            o.write(hb); data.writeTo(o)
        }
    }

    // Every model on the graphics chip draws with LoRAs from the app's list: a tiny made-up one per model (2 layers,
    // rank 2, kohya names), two at their own strengths for Anima. The job and the gallery record them.
    @Test fun dc_everyModelDrawsWithALora() {
        go("Create")
        for ((k, c) in menu.withIndex()) {
            val spec = LoraModels.byId(c.id) ?: continue
            if (!installed(c.id)) continue
            // on the AI chip LoRAs need the graphics chip, except Anima with a download that has LoRA slots
            if (!GpuEngine.usesGpu(ctx, c.id) && !Loras.npuReady(ctx, c.id)) {
                pickModel(c.name)
                if (c.id == "anima") scrollTo(By.textStartsWith("LoRAs on the AI chip need the newest Anima download"), "the note that Anima needs its newest download")
                else scrollTo(By.textStartsWith("LoRAs need ${spec.title} on the graphics chip"), "the note that LoRAs need the graphics chip")
                log("${c.name} is on the AI chip here: the LoRA note is shown"); continue
            }
            val pic = if (c.id in NEEDS_PICTURE) picture() ?: continue else null
            val names = (if (c.id == "anima") listOf("a", "b") else listOf("a")).map { "release-check-$k-$it.safetensors" }
            names.forEachIndexed { i, n -> tinyLora(File(Loras.dir(ctx), n), 5L + i, spec, i) }
            try {
                log("drawing with ${c.name} and ${names.size} LoRA(s)")
                pickModel(c.name)
                setPrompt(when (c.id) { "wan" -> "The light shifts slowly and the leaves move in a breeze."
                    "fibo" -> "Make it night with a starry sky, safe"; else -> "a quiet mountain village at dawn, safe" })
                if (pic != null) choosePicture(By.text(if (device.hasObject(By.text("Change"))) "Change" else "Choose picture"), pic)
                Upscaler.setAuto(ctx, false)
                val strengths = ArrayList<Float>()
                for ((i, n) in names.withIndex()) {
                    scrollTo(By.res("lora-button"), "the LoRA button").click()
                    need(By.text(Loras.title(n)), "${Loras.title(n)} in the menu").click()
                    val slider = scrollTo(By.res("lora-strength-$i"), "LoRA ${i + 1}'s strength slider")
                    if (names.size > 1) {
                        slider.visibleBounds.let { b -> device.click(b.left + (b.width() * (if (i == 0) 0.4 else 0.7)).toInt(), b.centerY()) }
                        Thread.sleep(400)
                    }
                    strengths.clear()
                    strengths.addAll(device.findObjects(By.text(java.util.regex.Pattern.compile("×[0-9.]+"))).map { o -> o.text.removePrefix("×").toFloat() })
                }
                log("${c.name} with LoRAs at $strengths")
                assertEquals("${c.name}: strengths shown for every LoRA", names.size, strengths.size)
                val job = if (c.id == "wan") {
                    val before = Queue.store.all().map { it.id }.toSet()
                    scrollTo(By.text("Draw"), "the Draw button").click()
                    waitForJob("wan", before, minutes = 15)
                } else draw(c.id, minutes = 10)
                assertEquals("${c.name}: the job's LoRAs", names, job.loras.map { it.name })
                for (i in names.indices) assertEquals("${c.name}: LoRA ${i + 1}'s strength in the job", strengths[i], job.loras[i].strength, 0.001f)
                val e = Gallery.list(ctx).firstOrNull { it.uri.toString() == job.resultUri } ?: fail("${c.name}: the LoRA picture is not in the gallery")
                assertEquals("${c.name}: the LoRAs in the gallery", job.loras, e.loras)
                for (n in names) scrollTo(By.desc("Remove ${Loras.title(n)}"), "the button that removes ${Loras.title(n)}").click()
                if (pic != null) scrollTo(By.text("Remove"), "the Remove button").click()
            } finally { names.forEach { Loras.remove(ctx, it) } }
        }
    }

    // The LoRAs page: a LoRA file handed over as if from the file picker (which never opens) is added under its model,
    // renamed and deleted there
    @Test fun dd_lorasPage() {
        val src = File(ctx.cacheDir, "release-check-upload.safetensors")
        tinyLora(src, 9, LoraModels.ANIMA, 0)
        val before = Loras.infos(ctx).map { it.file }.toSet()
        var added: String? = null
        try {
            go("LoRAs")
            Intents.init()
            try {
                intending(not(isInternal())).respondWith(Instrumentation.ActivityResult(Activity.RESULT_OK, Intent().setData(Uri.fromFile(src))))
                need(By.res("loras-add"), "the Add button").click()
                need(By.textStartsWith("Added "), "the note that the LoRA was added")
            } finally { Intents.release() }
            val info = Loras.infos(ctx).firstOrNull { it.file !in before } ?: fail("the added LoRA is not in the list")
            added = info.file
            assertEquals("the added LoRA's model", "anima", info.model)
            need(By.text("Anima"), "the Anima section")
            need(By.res("lora-row-${info.file}"), "the added LoRA's row").click()
            need(By.text("Rename"), "Rename in the row's menu").click()
            need(By.res("lora-rename-field"), "the rename box").text = "Release check LoRA"
            need(By.text("Save"), "the Save button").click()
            need(By.text("Release check LoRA"), "the new name on the page")
            assertEquals("the new name in the list", "Release check LoRA", Loras.title(ctx, info.file))
            need(By.res("lora-row-${info.file}"), "the renamed LoRA's row").click()
            need(By.text("Delete"), "Delete in the row's menu").click()
            need(By.text("Delete Release check LoRA?"), "the question before deleting")
            need(By.text("Delete"), "the Delete button").click()
            need(By.textStartsWith("Deleted "), "the note that the LoRA was deleted")
            assertTrue("the LoRA file is still there", Loras.file(ctx, info.file) == null)
            added = null
        } finally {
            src.delete()
            added?.let { Loras.remove(ctx, it) }
        }
    }

    // Anima follows a guide picture, and its result can be made 4x bigger
    @Test fun da_animaFollowsAGuideAndUpscales() {
        if (!installed("anima")) { log("Anima is not on this phone"); return }
        go("Create")
        val pic = picture() ?: return
        log("Anima with a guide picture, then 4x")
        pickModel("Anima")
        setPrompt("masterpiece, best quality, safe, 1girl, solo, smile, outdoors")
        choosePicture(By.text("Guide picture"), pic)
        // "Upscale every new picture" on: the result is already 4x, and must not be offered 4x again (that crashed
        // the app out of memory, 2026-11-24)
        Upscaler.setAuto(ctx, true)
        draw("anima", minutes = 5)
        scrollTo(By.text("Use as guide"), "the picture's buttons")
        if (device.hasObject(By.text("Upscale 4×"))) fail("an upscaled picture is offered Upscale 4× again")
        Upscaler.setAuto(ctx, false)
        draw("anima", minutes = 5)
        scrollTo(By.text("Upscale 4×"), "the Upscale button").click()
        need(By.textStartsWith("Upscaled to"), "the 4x picture", ms = 120_000)
    }

    @Test fun e_chatAnswersAndDraws() {
        if (LocalLing.store(ctx).installed(ctx) == null) { log("no chat model on this phone"); return }
        go("Chat")
        device.findObject(By.desc("New chat"))?.click()
        need(By.res("message"), "the message box").text = "Draw a red fox sitting in the snow, safe"
        need(By.desc("Send"), "the Send button").click()
        need(By.text("Draw this?"), "the picture card in the chat", ms = 300_000)
        val before = Queue.store.all().map { it.id }.toSet()
        need(By.text("Draw"), "the card's Draw button").click()
        val drawn = poll(30_000) { Queue.store.all().firstOrNull { it.id !in before && it.origin.startsWith("chat:") } }
        val job = waitForJob((drawn ?: error("the card added no job")).model, before, minutes = 10)
        assertTrue("not marked as from the chat: ${job.origin}", job.origin.startsWith("chat:"))
        // and a plain answer, in the same chat
        need(By.res("message"), "the message box").text = "Reply with one word: hello"
        need(By.desc("Send"), "the Send button").click()
        val t0 = System.currentTimeMillis()
        while (System.currentTimeMillis() - t0 < 300_000 && (Chat.busy() || lastAnswer().isNullOrBlank())) Thread.sleep(2_000)
        assertTrue("the chat gave no answer", !lastAnswer().isNullOrBlank())
    }

    private fun lastAnswer(): String? = chats().list().firstOrNull { it.id !in chatsBefore }?.msgs?.lastOrNull()
        ?.let { it as? Msg.Assistant }?.text

    @Test fun f_galleryOpensUsesAndDeletes() {
        val mine = Gallery.list(ctx).filter { it.uri.toString() !in galleryBefore }
        if (mine.isEmpty()) { log("nothing drawn: the gallery check would touch your own pictures"); return }
        go("Gallery")
        need(By.res("gallery-item"), "a picture in the gallery").click()   // the newest: one of the check's own
        need(By.text("Use this prompt"), "the picture's page").click()
        assertEquals("Use this prompt did not fill the prompt", mine.first().prompt, need(By.res("prompt"), "the prompt box").text)
        val count = Gallery.list(ctx).size
        go("Gallery")
        need(By.res("gallery-item"), "a picture in the gallery").click()
        need(By.text("Delete"), "the Delete button").click()
        poll(10_000) { Gallery.list(ctx).size == count - 1 }
        assertEquals("Delete did not remove the picture", count - 1, Gallery.list(ctx).size)
    }

    @Test fun g_themeSwitches() {
        go("Settings")
        for ((label, mode) in listOf("Light" to ThemeMode.LIGHT, "Black" to ThemeMode.BLACK, "Phone" to ThemeMode.PHONE)) {
            scrollTo(By.text(label), "the $label theme").click()
            poll(3_000) { Look.mode == mode }
            assertEquals(mode, Look.mode)
        }
    }

    /** Holo, light and dark: the choice takes, the third button reads "Dark", and every page still opens in it. */
    @Test fun g2_holoStyleSwitches() {
        go("Settings")
        scrollTo(By.text("Holo"), "the Holo style").click()
        poll(3_000) { Look.style == AppStyle.HOLO }
        assertEquals(AppStyle.HOLO, Look.style)
        for ((label, mode) in listOf("Light" to ThemeMode.LIGHT, "Dark" to ThemeMode.BLACK)) {
            scrollTo(By.text(label), "the $label theme under Holo").click()
            poll(3_000) { Look.mode == mode }
            assertEquals(mode, Look.mode)
            a_everyPageOpens()
            go("LoRAs"); scrollTo(By.text("LoRAs"), "the LoRAs page under Holo")
            go("Settings")
        }
        scrollTo(By.text("Paper"), "the Paper style").click()
        poll(3_000) { Look.style == AppStyle.PAPER }
        assertEquals(AppStyle.PAPER, Look.style)
        scrollTo(By.text("Phone"), "the Phone theme").click()
    }

    /** Checks [f] every 0.3 s for up to [ms]; returns its first answer that is neither null nor false. */
    private fun <T> poll(ms: Long, f: () -> T?): T? {
        val t0 = System.currentTimeMillis()
        while (System.currentTimeMillis() - t0 < ms) {
            // a screen changing under us (a stale button) just means "not yet"
            fresh()
            runCatching { f() }.getOrNull()?.let { if (it != false) return it }
            Thread.sleep(300)
        }
        return null
    }
}
