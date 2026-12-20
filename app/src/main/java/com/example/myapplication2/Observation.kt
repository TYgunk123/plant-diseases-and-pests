package com.example.myapplication2

import android.content.Context
import org.json.JSONArray
import org.json.JSONObject
import java.text.ParsePosition
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.UUID

data class Observation(
    val id: String = UUID.randomUUID().toString(),
    val taxon: String,
    val site: String,
    val date: String,
    val count: Int,
    val habitat: String,
    val notes: String,
    val photo: String = "",
    val example: Boolean = false,
    val minutes: String = "",
    val area: String = "",
    val weather: String = ""
)

fun today(): String = SimpleDateFormat("yyyy-MM-dd", Locale.US).format(Date())

fun validObservationDate(value: String): Boolean {
    if (!Regex("[0-9]{4}-[0-9]{2}-[0-9]{2}").matches(value)) return false
    val format = SimpleDateFormat("yyyy-MM-dd", Locale.US).apply { isLenient = false }
    val position = ParsePosition(0)
    return format.parse(value, position) != null && position.index == value.length
}

fun validOptionalMeasure(value: String): Boolean =
    value.isBlank() || (Regex("[0-9]+(\\.[0-9]+)?").matches(value) &&
        (value.toDoubleOrNull()?.let { it.isFinite() && it > 0 } == true))

/** CSV 欄位加引號，並避免試算表將使用者輸入當成公式。 */
fun csvCell(value: String): String {
    val trimmed = value.trimStart()
    val safe = if (trimmed.isNotEmpty() && trimmed.first() in "=+-@") "'$value" else value
    return "\"" + safe.replace("\"", "\"\"") + "\""
}

fun observationsCsv(records: List<Observation>): String = buildString {
    append("日期,觀察對象,地點,數量,棲地,備註,資料類型,觀測時間_分鐘,樣區面積_平方公尺,天候\r\n")
    records.forEach { r ->
        append(listOf(r.date, r.taxon, r.site, r.count.toString(), r.habitat, r.notes,
            if (r.example) "示例" else "觀測", r.minutes, r.area, r.weather).joinToString(",") { csvCell(it) })
        append("\r\n")
    }
}

/** 依手動輸入的名稱加總；不同名稱與示例資料分開計算。 */
fun countByTaxon(records: List<Observation>, examples: Boolean): List<Pair<String, Long>> =
    records.filter { it.example == examples }
        .groupBy { it.taxon.trim() }
        .map { (name, rows) -> name to rows.sumOf { it.count.toLong() } }
        .sortedWith(compareByDescending<Pair<String, Long>> { it.second }.thenBy { it.first })

/** 紀錄保留在裝置內；照片另存於 app 私有目錄。 */
class ObservationStore(context: Context) {
    private val prefs = context.applicationContext.getSharedPreferences("field_journal", Context.MODE_PRIVATE)

    fun read(): List<Observation> {
        val raw = prefs.getString("records", null) ?: return emptyList()
        return runCatching {
            val array = JSONArray(raw)
            (0 until array.length()).map { i ->
                val o = array.getJSONObject(i)
                Observation(o.getString("id"), o.getString("taxon"), o.getString("site"),
                    o.getString("date"), o.getInt("count"), o.optString("habitat"),
                    o.optString("notes"), o.optString("photo"), o.optBoolean("example"),
                    o.optString("minutes"), o.optString("area"), o.optString("weather"))
            }
        }.getOrElse { emptyList() }
    }

    fun write(records: List<Observation>) {
        val array = JSONArray()
        records.forEach { r ->
            array.put(JSONObject().apply {
                put("id", r.id)
                put("taxon", r.taxon)
                put("site", r.site)
                put("date", r.date)
                put("count", r.count)
                put("habitat", r.habitat)
                put("notes", r.notes)
                put("photo", r.photo)
                put("example", r.example)
                put("minutes", r.minutes)
                put("area", r.area)
                put("weather", r.weather)
            })
        }
        prefs.edit().putString("records", array.toString()).apply()
    }
}
