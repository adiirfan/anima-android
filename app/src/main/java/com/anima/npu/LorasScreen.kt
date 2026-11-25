package com.anima.npu

import android.net.Uri
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.semantics.testTagsAsResourceId
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.DropdownMenu
import androidx.compose.material3.DropdownMenuItem
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

/** The size of a LoRA file as the page shows it: "92 MB", "1.4 GB", "640 KB". */
fun loraSize(bytes: Long): String = when {
    bytes >= 1_000_000_000L -> "%.1f GB".format(bytes / 1e9)
    bytes >= 1_000_000L -> "${(bytes + 500_000L) / 1_000_000L} MB"
    else -> "${maxOf(1L, (bytes + 500L) / 1000L)} KB"
}

/** The line under a LoRA's name: rank and size, layers the app leaves out, and whether its model can use it yet. */
fun loraDetail(i: Loras.LoraInfo): String {
    val ready = LoraModels.byId(i.model)?.ready ?: false
    return "rank ${i.rank} · ${loraSize(i.bytes)}" +
        (if (i.skipped > 0) " · ${i.skipped} layer${if (i.skipped == 1) "" else "s"} left out" else "") +
        (if (!ready) " · Not usable yet" else "")
}

/**
 * The LoRAs page: the user's LoRA files, filed under the model each is for (one card per model, in the app's model
 * order), with Add, Rename and Delete. Which LoRAs a picture uses, and how strongly, is chosen on Create.
 */
@Composable
fun LorasScreen() {
    val ctx = LocalContext.current
    val p = LocalPaper.current
    val scope = rememberCoroutineScope()
    var all by remember { mutableStateOf<List<Loras.LoraInfo>?>(null) }
    var status by remember { mutableStateOf("") }
    var adding by remember { mutableStateOf(false) }
    var renaming by remember { mutableStateOf<Loras.LoraInfo?>(null) }
    var deleting by remember { mutableStateOf<Loras.LoraInfo?>(null) }
    suspend fun reload() { all = withContext(Dispatchers.IO) { Loras.infos(ctx) } }
    LaunchedEffect(Unit) { reload() }

    val pick = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocument()) { uri: Uri? ->
        if (uri != null) scope.launch {
            adding = true; status = "Adding the LoRA…"
            try {
                val i = withContext(Dispatchers.IO) { Loras.add(ctx, uri) }
                status = "Added ${i.title} to ${LoraModels.byId(i.model)?.title ?: i.model}"
            } catch (e: Exception) {
                status = e.message ?: "Could not add that file"
            } finally { adding = false; reload() }
        }
    }

    Column(Modifier.fillMaxSize().verticalScroll(rememberScrollState()).padding(16.dp),
        verticalArrangement = Arrangement.spacedBy(12.dp)) {
        BigButton(if (adding) "Adding…" else "Add a LoRA file", AppIcons.Add, enabled = !adding, busy = adding,
            modifier = Modifier.fillMaxWidth().testTag("loras-add")) { pick.launch(arrayOf("*/*")) }
        if (status.isNotEmpty()) Text(status, style = MaterialTheme.typography.bodySmall, color = p.muted,
            modifier = Modifier.padding(horizontal = 4.dp).testTag("loras-status"))
        val list = all
        when {
            list == null -> Text("Reading your LoRAs…", style = MaterialTheme.typography.bodySmall, color = p.muted)
            list.isEmpty() -> PaperCard(Modifier.fillMaxWidth()) {
                Text("No LoRAs yet. Add .safetensors files made for the models in this app.", fontSize = 14.sp, color = p.muted)
            }
            else -> for (m in LoraModels.ALL) {
                val mine = list.filter { it.model == m.id }
                if (mine.isEmpty()) continue
                SectionLabel(m.title)
                PaperCard(Modifier.fillMaxWidth(), padding = PaddingValues(horizontal = 16.dp)) {
                    mine.forEachIndexed { k, i ->
                        var menu by remember(i.file) { mutableStateOf(false) }
                        Box {
                            PaperRow(Modifier.clickable { menu = true }.testTag("lora-row-${i.file}"), divider = k < mine.lastIndex) {
                                Column(Modifier.weight(1f)) {
                                    Text(i.title, fontSize = 15.sp, fontWeight = FontWeight.Medium, maxLines = 1, overflow = TextOverflow.Ellipsis)
                                    Text(loraDetail(i), style = MaterialTheme.typography.bodySmall, color = p.muted)
                                }
                                Icon(AppIcons.More, "Options for ${i.title}", tint = p.muted)
                            }
                            DropdownMenu(menu, { menu = false }) {
                                DropdownMenuItem(text = { Text("Rename") }, onClick = { menu = false; renaming = i })
                                DropdownMenuItem(text = { Text("Delete") }, onClick = { menu = false; deleting = i })
                            }
                        }
                    }
                }
            }
        }
        Spacer(Modifier.height(8.dp))
    }

    renaming?.let { i ->
        var t by remember(i.file) { mutableStateOf(i.title) }
        AlertDialog(onDismissRequest = { renaming = null }, title = { Text("Rename LoRA") },
            text = { OutlinedTextField(t, { t = it }, singleLine = true, modifier = Modifier.semantics { testTagsAsResourceId = true }.testTag("lora-rename-field")) },   // a dialog is its own window: its tags need this too
            confirmButton = { TextButton(onClick = {
                renaming = null
                scope.launch { withContext(Dispatchers.IO) { Loras.rename(ctx, i.file, t) }; reload() }
            }) { Text("Save") } },
            dismissButton = { TextButton(onClick = { renaming = null }) { Text("Cancel") } })
    }
    deleting?.let { i ->
        AlertDialog(onDismissRequest = { deleting = null }, title = { Text("Delete ${i.title}?") },
            text = { Text("Pictures already drawn keep their record.") },
            confirmButton = { TextButton(onClick = {
                deleting = null
                scope.launch {
                    withContext(Dispatchers.IO) { Loras.remove(ctx, i.file) }
                    status = "Deleted ${i.title}"; reload()
                }
            }) { Text("Delete") } },
            dismissButton = { TextButton(onClick = { deleting = null }) { Text("Cancel") } })
    }
}
