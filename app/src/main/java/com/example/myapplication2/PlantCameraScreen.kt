package com.example.myapplication2

import android.Manifest
import android.content.pm.PackageManager
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.Preview
import androidx.camera.core.AspectRatio
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.*
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.unit.dp
import androidx.compose.ui.viewinterop.AndroidView
import androidx.core.content.ContextCompat
import androidx.lifecycle.compose.LocalLifecycleOwner
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean

private data class LivePlantResult(
    val width: Int, val height: Int, val candidates: List<Pair<String, Float>>
)

/** Classifies the centered square shown in the preview. The model has no box annotations. */
@Composable
fun PlantCameraScreen() {
    val context = LocalContext.current
    val lifecycle = LocalLifecycleOwner.current
    val main = remember(context) { ContextCompat.getMainExecutor(context) }
    var permitted by remember {
        mutableStateOf(ContextCompat.checkSelfPermission(context, Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED)
    }
    val permission = rememberLauncherForActivityResult(ActivityResultContracts.RequestPermission()) { permitted = it }
    var result by remember { mutableStateOf<LivePlantResult?>(null) }
    var status by remember { mutableStateOf("正在啟動相機") }
    val previewView = remember(context) {
        PreviewView(context).apply {
            implementationMode = PreviewView.ImplementationMode.COMPATIBLE
            scaleType = PreviewView.ScaleType.FIT_CENTER
        }
    }
    if (!permitted) {
        Column(Modifier.padding(20.dp), verticalArrangement = Arrangement.spacedBy(12.dp)) {
            Text("請授權相機以分析植物影像。", color = Paper)
            Button(onClick = { permission.launch(Manifest.permission.CAMERA) }) { Text("授權相機") }
        }
        return
    }
    DisposableEffect(lifecycle) {
        val active = AtomicBoolean(true)
        val executor = Executors.newSingleThreadExecutor()
        var provider: ProcessCameraProvider? = null
        var classifier: PlantClassifier? = null
        val future = ProcessCameraProvider.getInstance(context)
        future.addListener({
            if (active.get()) {
                try {
                    val camera = future.get()
                    provider = camera
                    val preview = Preview.Builder().setTargetAspectRatio(AspectRatio.RATIO_4_3).build()
                    preview.setSurfaceProvider(previewView.surfaceProvider)
                    val analysis = ImageAnalysis.Builder()
                        .setTargetAspectRatio(AspectRatio.RATIO_4_3)
                        .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_RGBA_8888)
                        .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST).build()
                    var lastTime = 0L
                    analysis.setAnalyzer(executor) { frame ->
                        try {
                            val now = android.os.SystemClock.elapsedRealtime()
                            if (active.get() && now - lastTime >= 600) {
                                lastTime = now
                                if (classifier == null) classifier = PlantClassifier(context)
                                val image = PlantClassifier.rotatedFrame(frame)
                                try {
                                    val region = PlantClassifier.centerRegion(image)
                                    try {
                                        val candidates = classifier!!.classify(region)
                                        val next = LivePlantResult(image.width, image.height, candidates)
                                        main.execute {
                                            if (active.get()) { result = next; status = "即時分析中" }
                                        }
                                    } finally { if (region !== image) region.recycle() }
                                } finally { image.recycle() }
                            }
                        } catch (e: Exception) {
                            main.execute { if (active.get()) status = "分析失敗 · ${e.message.orEmpty()}" }
                        } finally { frame.close() }
                    }
                    camera.unbindAll()
                    camera.bindToLifecycle(lifecycle, CameraSelector.DEFAULT_BACK_CAMERA, preview, analysis)
                    status = "等待影像分析"
                } catch (e: Exception) {
                    status = "相機啟動失敗 · ${e.message.orEmpty()}"
                }
            }
        }, main)
        onDispose {
            active.set(false)
            provider?.unbindAll()
            executor.execute { classifier?.close() }
            executor.shutdown()
        }
    }
    Column(Modifier.fillMaxSize().padding(12.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
        Box(Modifier.fillMaxWidth().weight(1f).background(Ink)) {
            AndroidView(factory = { previewView }, modifier = Modifier.fillMaxSize())
            val live = result
            Canvas(Modifier.fillMaxSize()) {
                    val width = live?.width ?: 3
                    val height = live?.height ?: 4
                    val scale = minOf(size.width / width, size.height / height)
                    val side = minOf(width, height) * PlantClassifier.REGION_FRACTION * scale
                    drawRect(Mint, Offset((size.width - side) / 2, (size.height - side) / 2),
                        Size(side, side), style = Stroke(3.dp.toPx()))
            }
        }
        Text(status, color = Mint)
        val top = result?.candidates?.firstOrNull()
        Text(top?.let { "${PlantClassifier.displayLabel(it.first)} · ${(it.second * 100).toInt()}%" }
            ?: "將葉片置於分析區域", color = Paper)
        Text("框內為分類範圍，病斑位置需人工確認。", color = Muted)
    }
}
