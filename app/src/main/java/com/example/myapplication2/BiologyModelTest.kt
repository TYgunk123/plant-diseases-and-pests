package com.example.myapplication2

import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.ImageDecoder
import android.net.Uri
import android.os.Build
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.Image
import androidx.compose.foundation.layout.*
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

private fun readPhoto(context: Context, uri: Uri): Bitmap {
    val resolver = context.contentResolver
    if (Build.VERSION.SDK_INT >= 28) {
        val source = ImageDecoder.createSource(resolver, uri)
        return ImageDecoder.decodeBitmap(source) { decoder, info, _ ->
            val longest = maxOf(info.size.width, info.size.height)
            if (longest > 1600) {
                val scale = 1600f / longest
                decoder.setTargetSize(maxOf(1, (info.size.width * scale).toInt()),
                    maxOf(1, (info.size.height * scale).toInt()))
            }
            decoder.allocator = ImageDecoder.ALLOCATOR_SOFTWARE
        }
    }
    val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
    resolver.openInputStream(uri)?.use { BitmapFactory.decodeStream(it, null, bounds) }
    var sample = 1
    while (maxOf(bounds.outWidth, bounds.outHeight) / sample > 1600) sample *= 2
    return requireNotNull(resolver.openInputStream(uri)?.use {
        BitmapFactory.decodeStream(it, null, BitmapFactory.Options().apply { inSampleSize = sample })
    }) { "無法讀取影像" }
}


private fun classifyPlant(context: Context, image: Bitmap): List<Pair<String, Float>> =
    PlantClassifier(context).use { it.classify(image) }

@Composable
internal fun BiologyModelTest() {
    val context = LocalContext.current
    val scope = rememberCoroutineScope()
    val available = remember {
        val assets = context.assets.list("")?.toSet().orEmpty()
        "plant_classifier.tflite" in assets && "plant_labels.txt" in assets
    }
    var bitmap by remember { mutableStateOf<Bitmap?>(null) }
    var results by remember { mutableStateOf<List<Pair<String, Float>>>(emptyList()) }
    var busy by remember { mutableStateOf(false) }
    var error by remember { mutableStateOf("") }
    val picker = rememberLauncherForActivityResult(ActivityResultContracts.GetContent()) { uri ->
        if (uri != null) {
            busy = true
            error = ""
            scope.launch {
                val result = withContext(Dispatchers.IO) {
                    runCatching {
                        val image = readPhoto(context, uri)
                        image to classifyPlant(context, image)
                    }
                }
                result.onSuccess { (image, found) -> bitmap = image; results = found }
                    .onFailure { error = it.message ?: "模型測試失敗" }
                busy = false
            }
        }
    }
    Page {
        Eyebrow("PLANT CLASSIFIER")
        Text("植物葉片分類", color = Paper, fontSize = 26.sp, fontWeight = FontWeight.Bold)
        if (!available) {
            Text("尚未植入植物分類模型。請參閱 README 的訓練流程。", color = Amber)
        } else {
            Text("選擇葉片照片，查看模型最相近的三個類別。結果僅供人工判讀參考。", color = Muted)
            Button(onClick = { picker.launch("image/*") }, enabled = !busy) {
                Text(if (busy) "辨識中…" else "選擇葉片照片")
            }
            if (error.isNotEmpty()) Text(error, color = Amber)
            val image = bitmap
            if (image != null) {
                Image(image.asImageBitmap(), "測試照片", Modifier.fillMaxWidth().heightIn(max = 360.dp),
                    contentScale = ContentScale.Fit)
                Text("分類候選", color = Paper, fontWeight = FontWeight.Bold)
                results.forEach { (label, score) ->
                    Text(PlantClassifier.displayLabel(label) + "  " +
                        String.format(java.util.Locale.US, "%.1f%%", score * 100), color = Muted)
                }
            }
        }
    }
}
