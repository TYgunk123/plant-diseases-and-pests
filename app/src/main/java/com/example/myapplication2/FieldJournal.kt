package com.example.myapplication2

import android.content.Context
import android.graphics.BitmapFactory
import android.net.Uri
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.compose.ui.window.Dialog
import androidx.compose.ui.window.DialogProperties
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File
import java.util.UUID

private fun photoFile(context: Context, name: String): File? =
    if (Regex("[a-f0-9-]{36}\\.img").matches(name)) File(File(context.filesDir, "field_photos"), name) else null

private fun copyPhoto(context: Context, uri: Uri): String {
    val name = "${UUID.randomUUID()}.img"
    val file = requireNotNull(photoFile(context, name))
    file.parentFile?.mkdirs()
    try {
        val input = requireNotNull(context.contentResolver.openInputStream(uri))
        input.use { source ->
            file.outputStream().use { out ->
                val buffer = ByteArray(8192)
                var total = 0L
                while (true) {
                    val n = source.read(buffer)
                    if (n < 0) break
                    total += n
                    require(total <= 12 * 1024 * 1024) { "照片超過 12 MB" }
                    out.write(buffer, 0, n)
                }
            }
        }
        val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
        BitmapFactory.decodeFile(file.absolutePath, bounds)
        require(bounds.outWidth > 0 && bounds.outHeight > 0) { "無法讀取此影像格式" }
        return name
    } catch (e: Exception) {
        file.delete()
        throw e
    }
}

@Composable
private fun Photo(name: String, modifier: Modifier = Modifier) {
    val context = LocalContext.current
    val bitmap by produceState<android.graphics.Bitmap?>(null, name) {
        value = withContext(Dispatchers.IO) {
            val file = photoFile(context, name) ?: return@withContext null
            val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
            BitmapFactory.decodeFile(file.absolutePath, bounds)
            var sample = 1
            while (bounds.outWidth / sample > 900 || bounds.outHeight / sample > 900) sample *= 2
            BitmapFactory.decodeFile(file.absolutePath, BitmapFactory.Options().apply { inSampleSize = sample })
        }
    }
    val image = bitmap
    if (image != null) {
        Image(image.asImageBitmap(), "觀測照片", modifier, contentScale = ContentScale.Crop)
    }
}

@Composable
internal fun FieldJournal() {
    val context = LocalContext.current
    val store = remember { ObservationStore(context) }
    var records by remember { mutableStateOf(store.read()) }
    var editing by remember { mutableStateOf<Observation?>(null) }
    var editorOpen by remember { mutableStateOf(false) }
    var message by remember { mutableStateOf("") }
    var query by rememberSaveable { mutableStateOf("") }
    var showExamples by rememberSaveable { mutableStateOf(false) }
    val scope = rememberCoroutineScope()
    fun update(next: List<Observation>) {
        store.write(next)
        records = next
    }
    val export = rememberLauncherForActivityResult(ActivityResultContracts.CreateDocument("text/csv")) { uri ->
        if (uri != null) {
            val snapshot = records.toList()
            scope.launch {
                val result = withContext(Dispatchers.IO) {
                    runCatching {
                        requireNotNull(context.contentResolver.openOutputStream(uri)).use {
                            it.write(("\uFEFF" + observationsCsv(snapshot)).toByteArray(Charsets.UTF_8))
                        }
                    }
                }
                message = if (result.isSuccess) "CSV 已匯出。" else "匯出失敗，請確認儲存位置後重試。"
            }
        }
    }
    Page {
        Eyebrow("FIELD JOURNAL  /  03")
        Text("野外紀錄", color = Paper, fontSize = 28.sp, fontWeight = FontWeight.Bold)
        Text("手動記錄觀察對象、地點與數量，建立可匯出的觀測資料。", color = Muted, lineHeight = 22.sp)
        Block {
            Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween) {
                Column {
                    Text("觀測筆數", color = Muted, fontSize = 12.sp)
                    Text("${records.size}", color = Mint, fontSize = 28.sp, fontWeight = FontWeight.Bold)
                }
                Column {
                    Text("個體數合計", color = Muted, fontSize = 12.sp)
                    Text("${records.sumOf { it.count.toLong() }}", color = Mint, fontSize = 28.sp, fontWeight = FontWeight.Bold)
                }
            }
            Text("含示例紀錄時，合計也會包含示例。", color = Muted, fontSize = 12.sp)
            Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                Button(onClick = { editing = null; editorOpen = true },
                    colors = ButtonDefaults.buttonColors(containerColor = Mint, contentColor = Ink)) {
                    Text("新增紀錄")
                }
                OutlinedButton(onClick = { export.launch("field-observations.csv") }, enabled = records.isNotEmpty()) {
                    Text("匯出 CSV")
                }
            }
        }
        if (message.isNotEmpty()) {
            Text(message, Modifier.clickable { message = "" }, color = Amber, fontSize = 13.sp)
        }
        if (records.isEmpty()) {
            Block {
                Text("尚無觀測紀錄", color = Paper, fontWeight = FontWeight.Bold)
                Text("新增一筆現地觀察，或載入一筆虛構示例熟悉欄位。", color = Muted)
                OutlinedButton(onClick = {
                    update(listOf(Observation(taxon = "蝴蝶（示例）", site = "校園花圃 A",
                        date = today(), count = 3, habitat = "草地邊緣",
                        notes = "虛構資料，供操作展示。", example = true, minutes = "10",
                        area = "20", weather = "晴")))
                }) { Text("載入示例") }
            }
        }
        if (records.isNotEmpty()) {
            val totals = countByTaxon(records, showExamples)
            Block {
                Text("對象數量分布", color = Paper, fontSize = 18.sp, fontWeight = FontWeight.Bold)
                Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    FilterChip(!showExamples, { showExamples = false }, label = { Text("現地紀錄") })
                    FilterChip(showExamples, { showExamples = true }, label = { Text("示例資料") })
                }
                if (totals.isEmpty()) Text("此類別尚無資料。", color = Muted)
                val max = totals.firstOrNull()?.second?.coerceAtLeast(1L) ?: 1L
                totals.take(5).forEach { (name, count) ->
                    Text("$name  ·  $count 個體", color = Muted, fontSize = 13.sp)
                    Box(Modifier.fillMaxWidth().height(8.dp).background(Line, RoundedCornerShape(4.dp))) {
                        if (count > 0) Box(Modifier.fillMaxWidth(count.toFloat() / max.toFloat())
                            .height(8.dp).background(Mint, RoundedCornerShape(4.dp)))
                    }
                }
                Text("依輸入名稱加總，最多顯示五項。各次觀察可能重複計數。", color = Muted, fontSize = 12.sp)
            }
            OutlinedTextField(query, { query = it }, modifier = Modifier.fillMaxWidth(),
                label = { Text("搜尋對象或地點") }, singleLine = true)
        }
        val visible = records.filter {
            it.taxon.contains(query.trim(), ignoreCase = true) || it.site.contains(query.trim(), ignoreCase = true)
        }.sortedByDescending { it.date }
        if (records.isNotEmpty() && visible.isEmpty()) Text("沒有符合搜尋的紀錄。", color = Muted)
        visible.forEach { record ->
            Block {
                Text(if (record.example) "示例資料" else "現地紀錄", color = if (record.example) Amber else Mint,
                    fontSize = 12.sp, fontWeight = FontWeight.Bold)
                Text(record.taxon, color = Paper, fontSize = 20.sp, fontWeight = FontWeight.Bold)
                Text("${record.date}  ·  ${record.site}  ·  ${record.count} 個體", color = Muted)
                if (record.habitat.isNotBlank()) Text("棲地  ${record.habitat}", color = Muted)
                if (record.minutes.isNotBlank() || record.area.isNotBlank() || record.weather.isNotBlank()) {
                    Text(listOfNotNull(
                        record.minutes.takeIf { it.isNotBlank() }?.let { "$it 分鐘" },
                        record.area.takeIf { it.isNotBlank() }?.let { "$it m²" },
                        record.weather.takeIf { it.isNotBlank() }
                    ).joinToString("  ·  "), color = Muted, fontSize = 13.sp)
                }
                if (record.notes.isNotBlank()) Text(record.notes, color = Muted)
                if (record.photo.isNotEmpty()) Photo(record.photo, Modifier.fillMaxWidth().height(140.dp))
                TextButton(onClick = { editing = record; editorOpen = true }) { Text("編輯紀錄", color = Mint) }
            }
        }
        Text("紀錄與照片儲存於本機。CSV 包含文字欄位，不含照片。", color = Muted, fontSize = 12.sp)
    }
    if (editorOpen) {
        ObservationEditor(editing, onDismiss = { editorOpen = false },
            onSave = { updated ->
                val previous = records.find { it.id == updated.id }
                update(listOf(updated) + records.filterNot { it.id == updated.id })
                if (previous != null && previous.photo != updated.photo) photoFile(context, previous.photo)?.delete()
                editorOpen = false
                message = "紀錄已儲存。"
            },
            onDelete = { record ->
                update(records.filterNot { it.id == record.id })
                photoFile(context, record.photo)?.delete()
                editorOpen = false
                message = "紀錄已刪除。"
            })
    }
}

@Composable
private fun ObservationEditor(
    original: Observation?, onDismiss: () -> Unit, onSave: (Observation) -> Unit, onDelete: (Observation) -> Unit
) {
    val context = LocalContext.current
    val scope = rememberCoroutineScope()
    var taxon by rememberSaveable { mutableStateOf(original?.taxon.orEmpty()) }
    var site by rememberSaveable { mutableStateOf(original?.site.orEmpty()) }
    var date by rememberSaveable { mutableStateOf(original?.date ?: today()) }
    var count by rememberSaveable { mutableStateOf(original?.count?.toString() ?: "1") }
    var habitat by rememberSaveable { mutableStateOf(original?.habitat.orEmpty()) }
    var notes by rememberSaveable { mutableStateOf(original?.notes.orEmpty()) }
    var photo by rememberSaveable { mutableStateOf(original?.photo.orEmpty()) }
    var minutes by rememberSaveable { mutableStateOf(original?.minutes.orEmpty()) }
    var area by rememberSaveable { mutableStateOf(original?.area.orEmpty()) }
    var weather by rememberSaveable { mutableStateOf(original?.weather.orEmpty()) }
    var error by remember { mutableStateOf("") }
    var busy by remember { mutableStateOf(false) }
    var confirmDelete by remember { mutableStateOf(false) }
    var confirmDiscard by remember { mutableStateOf(false) }
    val picker = rememberLauncherForActivityResult(ActivityResultContracts.GetContent()) { uri ->
        if (uri != null) {
            busy = true
            scope.launch {
                val result = withContext(Dispatchers.IO) { runCatching { copyPhoto(context, uri) } }
                result.onSuccess {
                    if (photo != original?.photo) photoFile(context, photo)?.delete()
                    photo = it
                    error = ""
                }.onFailure { error = it.message ?: "照片匯入失敗" }
                busy = false
            }
        }
    }
    fun discard() {
        if (photo != original?.photo) photoFile(context, photo)?.delete()
        onDismiss()
    }
    Dialog(onDismissRequest = { if (!busy) confirmDiscard = true },
        properties = DialogProperties(usePlatformDefaultWidth = false)) {
        Column(Modifier.fillMaxWidth().fillMaxHeight(.94f).background(Ink, RoundedCornerShape(20.dp))) {
            Row(Modifier.fillMaxWidth().padding(16.dp), verticalAlignment = Alignment.CenterVertically) {
                Text(if (original == null) "新增觀測" else "編輯觀測", Modifier.weight(1f),
                    color = Paper, fontSize = 22.sp, fontWeight = FontWeight.Bold)
                TextButton(onClick = { confirmDiscard = true }, enabled = !busy) { Text("關閉", color = Mint) }
            }
            Column(Modifier.weight(1f).verticalScroll(rememberScrollState()).padding(horizontal = 16.dp),
                verticalArrangement = Arrangement.spacedBy(10.dp)) {
                if (original?.example == true) Text("此筆為示例資料", color = Amber)
                JournalField(taxon, { taxon = it }, "觀察對象或暫定名稱")
                JournalField(site, { site = it }, "地點或樣區")
                JournalField(date, { date = it }, "日期 YYYY-MM-DD")
                JournalField(count, { if (it.all(Char::isDigit) && it.length <= 6) count = it }, "個體數")
                JournalField(habitat, { habitat = it }, "棲地")
                JournalField(minutes, { minutes = it }, "觀測時間（分鐘，選填）")
                JournalField(area, { area = it }, "樣區面積（m²，選填）")
                JournalField(weather, { weather = it }, "天候（選填）")
                JournalField(notes, { notes = it }, "觀測備註", multiline = true)
                if (photo.isNotEmpty()) Photo(photo, Modifier.fillMaxWidth().height(150.dp))
                Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    OutlinedButton(onClick = { picker.launch("image/*") }, enabled = !busy) {
                        Text(if (busy) "匯入中" else "選擇照片")
                    }
                    if (photo.isNotEmpty()) TextButton(onClick = {
                        if (photo != original?.photo) photoFile(context, photo)?.delete()
                        photo = ""
                    }, enabled = !busy) { Text("移除照片", color = Mint) }
                }
                if (error.isNotEmpty()) Text(error, color = Amber)
            }
            Row(Modifier.fillMaxWidth().padding(16.dp), horizontalArrangement = Arrangement.End) {
                if (original != null) TextButton(onClick = { confirmDelete = true }, enabled = !busy) {
                    Text("刪除", color = Amber)
                }
                Button(onClick = {
                    val n = count.toIntOrNull()
                    when {
                        taxon.isBlank() || site.isBlank() -> error = "請填寫觀察對象與地點。"
                        !validObservationDate(date) -> error = "請輸入有效日期，格式為 YYYY-MM-DD。"
                        n == null || n < 0 -> error = "請輸入非負整數個體數。"
                        !validOptionalMeasure(minutes.trim()) || !validOptionalMeasure(area.trim()) ->
                            error = "時間與面積請填正數，或留空。"
                        else -> onSave(Observation(id = original?.id ?: UUID.randomUUID().toString(),
                            taxon = taxon.trim(), site = site.trim(), date = date, count = n,
                            habitat = habitat.trim(), notes = notes.trim(), photo = photo,
                            example = original?.example ?: false, minutes = minutes.trim(),
                            area = area.trim(), weather = weather.trim()))
                    }
                }, enabled = !busy, colors = ButtonDefaults.buttonColors(containerColor = Mint, contentColor = Ink)) {
                    Text("儲存紀錄")
                }
            }
        }
        if (confirmDelete && original != null) {
            AlertDialog(onDismissRequest = { confirmDelete = false }, title = { Text("刪除這筆紀錄？") },
                text = { Text("紀錄與其照片將從本機移除。") },
                confirmButton = { TextButton(onClick = {
                    if (photo != original.photo) photoFile(context, photo)?.delete()
                    onDelete(original)
                }) { Text("刪除") } },
                dismissButton = { TextButton(onClick = { confirmDelete = false }) { Text("取消") } })
        }
        if (confirmDiscard) {
            AlertDialog(onDismissRequest = { confirmDiscard = false }, title = { Text("關閉編輯？") },
                text = { Text("尚未儲存的變更將會捨棄。") },
                confirmButton = { TextButton(onClick = { discard() }) { Text("捨棄並關閉") } },
                dismissButton = { TextButton(onClick = { confirmDiscard = false }) { Text("繼續編輯") } })
        }
    }
}

@Composable
private fun JournalField(value: String, onChange: (String) -> Unit, label: String, multiline: Boolean = false) {
    OutlinedTextField(value = value, onValueChange = { if (it.length <= 2000) onChange(it) },
        label = { Text(label) }, modifier = Modifier.fillMaxWidth(), singleLine = !multiline,
        minLines = if (multiline) 3 else 1)
}

