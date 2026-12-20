package com.example.myapplication2

import androidx.compose.ui.test.junit4.createAndroidComposeRule
import androidx.compose.ui.test.onNodeWithText
import androidx.compose.ui.test.performClick
import org.junit.Rule
import org.junit.Test

class PortfolioNavigationTest {
    @get:Rule val compose = createAndroidComposeRule<MainActivity>()

    @Test fun opensPlantAnalysis() {
        compose.onNodeWithText("植物辨識").performClick()
        compose.onNodeWithText("即時相機").assertExists()
        compose.onNodeWithText("野外紀錄").performClick()
    }
}
