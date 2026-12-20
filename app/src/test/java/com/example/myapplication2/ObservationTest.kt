package com.example.myapplication2

import org.junit.Assert.*
import org.junit.Test

class ObservationTest {
    private fun row(name: String, count: Int, example: Boolean = false) =
        Observation(taxon = name, site = "樣區 A", date = "2026-12-20", count = count,
            habitat = "草地", notes = "", example = example)

    @Test fun datesAreStrict() {
        assertTrue(validObservationDate("2024-02-29"))
        assertFalse(validObservationDate("2025-02-29"))
        assertFalse(validObservationDate("2026-13-01"))
        assertFalse(validObservationDate("2026-1-01"))
        assertFalse(validObservationDate("2026-01-01x"))
    }

    @Test fun csvEscapesQuotesAndFormulas() {
        assertEquals("\"a\"\"b\"", csvCell("a\"b"))
        assertEquals("\"' =1+1\"", csvCell(" =1+1"))
        assertEquals("\"a\nb\"", csvCell("a\nb"))
        assertTrue(observationsCsv(listOf(row("甲", 2, true))).contains("\"示例\""))
    }

    @Test fun countsKeepExamplesSeparate() {
        val rows = listOf(row("蝶", 2), row("蝶 ", 3), row("鳥", 4), row("鳥", 99, true))
        assertEquals(listOf("蝶" to 5L, "鳥" to 4L), countByTaxon(rows, false))
        assertEquals(listOf("鳥" to 99L), countByTaxon(rows, true))
        assertTrue(countByTaxon(emptyList(), false).isEmpty())
    }

    @Test fun measuresMustBePositiveWhenPresent() {
        assertTrue(validOptionalMeasure(""))
        assertTrue(validOptionalMeasure("12.5"))
        assertFalse(validOptionalMeasure("0"))
        assertFalse(validOptionalMeasure("-1"))
        assertFalse(validOptionalMeasure("NaN"))
    }
}
