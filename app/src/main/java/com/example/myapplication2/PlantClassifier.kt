package com.example.myapplication2

import android.content.Context
import android.graphics.Bitmap
import androidx.camera.core.ImageProxy
import android.graphics.Matrix
import org.tensorflow.lite.Interpreter
import java.nio.ByteBuffer
import java.nio.ByteOrder

/** Single on-device plant classifier. Use on one background thread at a time. */
class PlantClassifier(context: Context) : AutoCloseable {
    private val labels = context.assets.open("plant_labels.txt").bufferedReader(Charsets.UTF_8)
        .useLines { it.map(String::trim).filter(String::isNotEmpty).toList() }
    private val model = context.assets.open("plant_classifier.tflite").use { it.readBytes() }.let {
        ByteBuffer.allocateDirect(it.size).order(ByteOrder.nativeOrder()).apply { put(it); rewind() }
    }
    private val interpreter = Interpreter(model)
    private val input = ByteBuffer.allocateDirect(96 * 96 * 3 * 4).order(ByteOrder.nativeOrder())
    private val pixels = IntArray(96 * 96)
    private val output = Array(1) { FloatArray(labels.size) }

    init {
        require(interpreter.getInputTensor(0).shape().contentEquals(intArrayOf(1, 96, 96, 3)))
        require(interpreter.getOutputTensor(0).shape().contentEquals(intArrayOf(1, labels.size)))
    }

    fun classify(image: Bitmap): List<Pair<String, Float>> {
        val scaled = Bitmap.createScaledBitmap(image, 96, 96, true)
        scaled.getPixels(pixels, 0, 96, 0, 0, 96, 96)
        if (scaled !== image) scaled.recycle()
        input.clear()
        for (p in pixels) {
            input.putFloat(((p shr 16) and 255).toFloat())
            input.putFloat(((p shr 8) and 255).toFloat())
            input.putFloat((p and 255).toFloat())
        }
        input.rewind()
        interpreter.run(input, output)
        return labels.indices.sortedByDescending { output[0][it] }.take(3).map { labels[it] to output[0][it] }
    }

    override fun close() = interpreter.close()

    companion object {
        const val REGION_FRACTION = 0.72f

        fun rotatedFrame(frame: ImageProxy): Bitmap {
            val bitmap = frame.toBitmap()
            val rotation = frame.imageInfo.rotationDegrees
            if (rotation == 0) return bitmap
            val rotated = Bitmap.createBitmap(bitmap, 0, 0, bitmap.width, bitmap.height,
                Matrix().apply { postRotate(rotation.toFloat()) }, true)
            if (rotated !== bitmap) bitmap.recycle()
            return rotated
        }

        fun centerRegion(image: Bitmap): Bitmap {
            val side = (minOf(image.width, image.height) * REGION_FRACTION).toInt().coerceAtLeast(1)
            return Bitmap.createBitmap(image, (image.width - side) / 2, (image.height - side) / 2, side, side)
        }

        fun displayLabel(label: String): String {
            val plant = label.substringBefore("___").lowercase()
            val disease = label.substringAfter("___", "").lowercase().replace('_', ' ')
            val crop = listOf(
                "apple" to "蘋果", "blueberry" to "藍莓", "cherry" to "櫻桃",
                "corn" to "玉米", "grape" to "葡萄", "orange" to "柑橘",
                "peach" to "桃", "pepper" to "甜椒", "potato" to "馬鈴薯",
                "raspberry" to "覆盆子", "soybean" to "大豆", "squash" to "南瓜",
                "strawberry" to "草莓", "tomato" to "番茄"
            ).firstOrNull { plant.startsWith(it.first) }?.second ?: plant.replace('_', ' ')
            val condition = listOf(
                "healthy" to "健康", "cedar apple rust" to "雪松蘋果鏽病",
                "apple scab" to "黑星病", "black rot" to "黑腐病",
                "powdery mildew" to "白粉病", "cercospora" to "尾孢葉斑病",
                "common rust" to "普通鏽病", "northern leaf blight" to "北方葉枯病",
                "esca" to "葡萄黑麻疹病", "leaf blight" to "葉枯病",
                "haunglongbing" to "柑橘黃龍病", "bacterial spot" to "細菌性斑點病",
                "early blight" to "早疫病", "late blight" to "晚疫病",
                "leaf scorch" to "葉枯焦病", "leaf mold" to "葉黴病",
                "septoria leaf spot" to "殼針孢葉斑病", "spider mites" to "葉蟎危害",
                "target spot" to "靶斑病", "yellow leaf curl virus" to "黃化捲葉病毒病",
                "mosaic virus" to "嵌紋病毒病"
            ).firstOrNull { disease.contains(it.first) }?.second ?: disease.trim()
            return "$crop · $condition"
        }
    }
}
