package com.example.myapplication2

import androidx.activity.compose.BackHandler
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp

internal val Ink = Color(0xFF0B1720)
internal val Panel = Color(0xFF142630)
internal val Line = Color(0xFF28404A)
internal val Mint = Color(0xFF63E6BE)
internal val Paper = Color(0xFFEAF4F0)
internal val Muted = Color(0xFFA7BCC0)
internal val Amber = Color(0xFFFFCA78)

@Composable
fun PortfolioApp() {
    var tab by rememberSaveable { mutableIntStateOf(0) }
    var screen by rememberSaveable { mutableStateOf("") }
    BackHandler(enabled = screen.isNotEmpty()) { screen = "" }
    Column(Modifier.fillMaxSize().background(Ink).statusBarsPadding().navigationBarsPadding()) {
        Row(Modifier.fillMaxWidth().padding(16.dp), verticalAlignment = Alignment.CenterVertically) {
            Box(Modifier.size(36.dp).background(Mint, CircleShape), contentAlignment = Alignment.Center) {
                Text("植", color = Ink, fontWeight = FontWeight.Bold)
            }
            Spacer(Modifier.width(12.dp))
            Text("植物病蟲害辨識", color = Paper, fontSize = 20.sp, fontWeight = FontWeight.Bold)
        }
        HorizontalDivider(color = Line)
        if (screen.isNotEmpty()) {
            Text("‹ 返回", Modifier.clickable { screen = "" }.padding(16.dp), color = Mint)
            Box(Modifier.weight(1f)) {
                if (screen == "camera") PlantCameraScreen() else BiologyModelTest()
            }
        } else {
            Box(Modifier.weight(1f).fillMaxWidth()) {
                when (tab) {
                    0 -> Page {
                        Eyebrow("PLANT HEALTH")
                        Text("植物葉片觀測", color = Paper, fontSize = 30.sp, fontWeight = FontWeight.Bold)
                        Text("拍攝葉片，查看植物病害與蟲害分類候選，並記錄現地觀察。", color = Muted)
                        Block {
                            Text("影像分類", color = Mint, fontWeight = FontWeight.Bold)
                            Text("模型在裝置上離線執行。辨識結果僅供初步參考。", color = Paper)
                            Button(onClick = { screen = "camera" }) { Text("開啟相機") }
                        }
                        Block {
                            Text("照片辨識", color = Mint, fontWeight = FontWeight.Bold)
                            Button(onClick = { screen = "photo" }) { Text("選擇照片") }
                        }
                    }
                    1 -> Page {
                        Eyebrow("PLANT ANALYSIS")
                        Text("植物辨識", color = Paper, fontSize = 28.sp, fontWeight = FontWeight.Bold)
                        Block {
                            Text("即時相機", color = Mint, fontWeight = FontWeight.Bold)
                            Text("將葉片放入畫面中央的分析框。框內影像會定時分類。", color = Muted)
                            Button(onClick = { screen = "camera" }) { Text("開啟相機") }
                        }
                        Block {
                            Text("照片分類", color = Mint, fontWeight = FontWeight.Bold)
                            Button(onClick = { screen = "photo" }) { Text("選擇照片") }
                        }
                    }
                    2 -> FieldJournal()
                }
            }
            HorizontalDivider(color = Line)
            Row(Modifier.fillMaxWidth().background(Panel).padding(8.dp)) {
                listOf("首頁", "植物辨識", "野外紀錄").forEachIndexed { index, title ->
                    Box(Modifier.weight(1f).clickable { tab = index }.padding(12.dp), contentAlignment = Alignment.Center) {
                        Text(title, color = if (tab == index) Mint else Muted,
                            fontWeight = if (tab == index) FontWeight.Bold else FontWeight.Normal)
                    }
                }
            }
        }
    }
}

@Composable
internal fun Page(content: @Composable ColumnScope.() -> Unit) {
    Column(Modifier.fillMaxSize().verticalScroll(rememberScrollState()).padding(20.dp),
        verticalArrangement = Arrangement.spacedBy(16.dp), content = content)
}

@Composable
internal fun Eyebrow(text: String) {
    Text(text, color = Mint, fontSize = 11.sp, fontWeight = FontWeight.Bold, letterSpacing = 1.5.sp)
}

@Composable
internal fun Block(content: @Composable ColumnScope.() -> Unit) {
    Column(Modifier.fillMaxWidth().background(Panel, RoundedCornerShape(18.dp))
        .border(1.dp, Line, RoundedCornerShape(18.dp)).padding(18.dp),
        verticalArrangement = Arrangement.spacedBy(9.dp), content = content)
}
