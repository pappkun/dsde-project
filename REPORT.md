# รายงานโปรเจกต์: Bangkok CCTV Traffic & Environmental Pulse
**รายวิชา:** 2110403 Data Science and Data Engineering (DSDE-CEDT) — ภาคการศึกษา 2026/1  
**Repository:** https://github.com/pappkun/dsde-project.git  

---

## 1. บทคัดย่อและวัตถุประสงค์ (Executive Summary & Objective)

ในงานวิทยาศาสตร์ข้อมูล (Data Science) โลกความจริง ข้อมูลจำนวนมากไม่ได้อยู่ในรูปแบบตารางพร้อมใช้งาน (Structured Data) แต่เป็นข้อมูลไร้โครงสร้าง (Unstructured Data) เช่น ภาพจากกล้องจราจร CCTV ซึ่งมีความท้าทายทั้งด้านมุมกล้องที่หลากหลาย สภาพแสงกลางวัน–กลางคืน แสงสะท้อนจากถนนเปียก รวมถึงปัญหาคุณภาพสัญญาณ (ภาพเสีย ภาพค้าง ภาพมืด)

โปรเจกต์นี้จึงออกแบบและพัฒนา **End-to-End Data Science & Data Engineering Pipeline** เพื่อแปลงภาพดิบจากกล้องจราจรของกรุงเทพมหานคร (BMA) จำนวน **61,319 ภาพ จาก 100 จุดกล้อง** ตลอด 7 วัน (25–31 สิงหาคม 2026) ให้เป็นข้อมูลโครงสร้างที่มีคุณภาพ ผสานร่วมกับ **ข้อมูลภายนอกที่เก็บเพิ่ม 4 แหล่ง** (สภาพอากาศ, คุณภาพอากาศ, พิกัดสถานที่สำคัญ POI, และข้อมูลเขต กทม.) เพื่อวิเคราะห์รูปแบบเชิงพื้นที่–เวลา สร้างโมเดลพยากรณ์ความหนาแน่นจราจร ตรวจจับเหตุผิดปกติ และนำเสนอผ่าน **Interactive BI Dashboard**

---

## 2. ข้อมูลที่ใช้และการเก็บข้อมูลภายนอก (Dataset & Web Scraping)

### 2.1 ข้อมูลหลัก (Primary Dataset)
- **ภาพดิบ CCTV (`cctv_images/`):** จำนวน **61,319 ภาพ** ความละเอียด `352 × 288` RGB จากกล้อง **100 จุด** ครอบคลุม 7 วันเต็มตั้งแต่วันอังคารที่ 25 ส.ค. ถึงวันจันทร์ที่ 31 ส.ค. 2026 (เฉลี่ย 604–631 ภาพต่อกล้อง)
- **ข้อมูลพิกัดกล้อง (`cctv_info.csv`):** รหัสกล้อง ชื่อสถานที่ (ไทย/อังกฤษ) พิกัดละติจูด–ลองจิจูด และจำนวนภาพ

### 2.2 ข้อมูลภายนอกที่เก็บเพิ่ม (Required Task: Web Scraping & APIs — 4 แหล่ง)
ดำเนินการผ่านสคริปต์ `src/scrape_external_data.py` (แยกจากส่วน Data Engineering ตามเงื่อนไขโจทย์):

| ลำดับ | แหล่งข้อมูล | วิธีการเก็บข้อมูล | จำนวนข้อมูลที่เก็บได้ | บทบาทในการวิเคราะห์ |
| :---: | :--- | :--- | :--- | :--- |
| 1 | **Open-Meteo Historical Weather API** | REST API (`archive-api.open-meteo.com`) | 168 ชั่วโมง (มีฝนตก 63 ชม.) | วิเคราะห์ผลกระทบของฝนต่อรถติดและแสงสะท้อนบนถนนเปียก |
| 2 | **Open-Meteo Air Quality API** | REST API (`air-quality-api.open-meteo.com`) | 168 ชั่วโมง (`PM2.5`, `PM10`, `NO₂`, `CO`, `US AQI`) | วิเคราะห์ความสัมพันธ์ระหว่างปริมาณจราจรและมลพิษทางอากาศ (รวม Lag +1 ชม.) |
| 3 | **Wikidata Geospatial SPARQL API** | SPARQL Query (`query.wikidata.org`) | **367 POI** (สถานีรถไฟฟ้า 143, สถานศึกษา 125, รพ. 57, ห้าง 42) | คำนวณระยะห่างและความหนาแน่น POI รอบกล้องแต่ละตัวในรัศมี 1 กม. |
| 4 | **Wikipedia Bangkok Districts** | HTML Table Scraping (`List_of_districts_of_Bangkok`) | **50 เขต กทม.** (ประชากรและพิกัด) | จับคู่เชิงพื้นที่ระบุเขตของกล้องแต่ละจุดและบริบทประชากร |

---

## 3. สถาปัตยกรรมระบบแบบ End-to-End (System Architecture)

ระบบถูกออกแบบให้รันต่อกันแบบอัตโนมัติครบวงจรด้วยคำสั่งเดียว (`python run_pipeline.py`) แบ่งเป็น 5 ขั้นตอนหลักดังนี้:

```mermaid
flowchart LR
    subgraph EXT["Data Sources & Scraping"]
        A1["61,319 Raw CCTV Images\n(100 Cameras, 7 Days)"]
        A2["cctv_info.csv"]
        E1["Weather API\n(168 hrs)"]
        E2["Air Quality API\n(168 hrs)"]
        E3["Wikidata SPARQL\n(367 POIs)"]
        E4["Wikipedia Scrape\n(50 Districts)"]
    end

    subgraph DE["Component 1: Data Engineering"]
        B1["Parallel CV Feature Extraction\n(8-Core 4-Regime Median\nBackground Subtraction)"]
        B2["Quality Screening\n(Remove Corrupted/Blackout/Frozen)"]
        B3["Per-Camera 0-100 Normalization\n& Spatial-Temporal Integration\n(10,579 Camera-Hours)"]
    end

    subgraph DS["Component 2: Data Science"]
        C1["K-Means + PCA\n(4 Camera Archetypes)"]
        C2["Statistical Tests\n(Rain & Air Quality)"]
        C3["ML Forecasting\n(Ridge vs RF vs HGB)"]
        C4["Anomaly Detection\n(Z-score >= 2.0)"]
    end

    subgraph BI["Component 3 & 4: BI & Insights"]
        D1["Streamlit + Plotly\n5-Tab Interactive Dashboard"]
        D2["Actionable Urban Insights"]
    end

    A1 --> B1 --> B2 --> B3
    A2 --> B3
    E1 & E2 & E3 & E4 --> B3
    B3 --> C1 & C2 & C3 & C4 --> D1 --> D2
```

---

## 4. Component 1: Data Engineering

### 4.1 การสกัดฟีเจอร์จากภาพดิบด้วย Computer Vision (`src/extract_image_features.py`)
ประมวลผลภาพทั้งหมด 61,319 ภาพแบบขนาน (Parallel Processing 8 CPU cores ใช้เวลา ~6.5 นาที):
- **Filename Metadata Parsing:** แยก `camera_id` และวันเวลาที่ถ่าย (`YYYYMMDD_HHMMSS`) จากชื่อไฟล์
- **Road ROI Cropping:** ตัดส่วนบน 12% (ท้องฟ้า/ต้นไม้) และส่วนล่าง 10% (แถบ OSD timestamp ของกล้อง) ออก เพื่อไม่ให้ตัวอักษรบนภาพรบกวนการคำนวณ
- **Per-Camera 4-Regime Median Background Modeling:** เนื่องจากกล้อง CCTV เป็นกล้องติดประจำที่แต่สภาพแสงเปลี่ยนตามช่วงเวลา ระบบจึงสร้างภาพพื้นหลังถนนโล่ง (Median Background) แยกตาม **4 ช่วงแสงต่อกล้อง** (*Morning 06–10, Midday 11–15, Evening 16–19, Night 20–05*) แล้วคำนวณความต่างระหว่างภาพจริงกับพื้นหลัง ได้ฟีเจอร์หลัก:
  - `fg_occupancy` — สัดส่วนพื้นที่ผิวถนนที่มีวัตถุ/ยานพาหนะ
  - `fg_intensity` — ความเข้มเฉลี่ยของความต่างจากพื้นหลัง
  - `delta_edge_energy` — ความหนาแน่นเส้นขอบที่เพิ่มขึ้นจากถนนโล่ง (สะท้อนจำนวนและความหนาแน่นรถ)
  - `brightness_mean`, `saturation_mean`, `glare_ratio` — ตัวชี้วัดสภาพแสงและแสงสะท้อนจากถนนเปียก/ไฟหน้ารถ

### 4.2 การคัดกรองคุณภาพข้อมูล (Automated Data Quality Screening)
ระบบตรวจจับและคัดแยกภาพที่ผิดปกติโดยอัตโนมัติจากทั้งหมด 61,319 ภาพ:

| รายการตรวจสอบ | เกณฑ์การคัดกรอง | จำนวนภาพ | สัดส่วน |
| :--- | :--- | :---: | :---: |
| ภาพดิบทั้งหมด (Raw Images) | — | **61,319** | 100.00% |
| ภาพเสีย (Corrupted) | ไฟล์ขนาด < 1.5 KB หรือเปิดถอดรหัสไม่ได้ | 504 | 0.82% |
| ภาพมืด/สัญญาณดับ (Blackout) | ความสว่างเฉลี่ย < 14 หรือส่วนเบี่ยงเบน < 7 | 6 | 0.01% |
| ภาพค้าง (Frozen Feed) | ค่าความต่างจากเฟรมก่อนหน้า < 0.75 | 585 | 0.95% |
| **ภาพสมบูรณ์ที่นำมาวิเคราะห์ (Valid)** | ผ่านทุกเกณฑ์คุณภาพ | **60,224** | **98.21%** |

### 4.3 การปรับมาตรฐานรายกล้องและการเชื่อมโยงข้อมูล (`src/clean_and_integrate.py`)
- **Camera-Level Normalization:** เนื่องจากมุมกล้องและระยะซูมของแต่ละกล้องไม่เท่ากัน ระบบจึงทำ Robust Percentile Scaling (เปอร์เซ็นไทล์ที่ 2–98) แยกตามรายกล้อง แล้วรวมเป็น **Traffic Congestion Index (0–100)** ด้วยน้ำหนัก `50% fg_occupancy + 25% fg_intensity + 25% delta_edge_energy` ทำให้สามารถเปรียบเทียบระดับความหนาแน่นระหว่างกล้องทุกตัวได้อย่างเป็นธรรม
- **Spatial & Temporal Integration:** รวมข้อมูลเป็นรายชั่วโมงต่อกล้องได้ **10,579 camera-hours** เชื่อมกับข้อมูลอากาศและมลพิษตามชั่วโมง (`timestamp_hour`) และคำนวณระยะทาง Haversine จากกล้องทุกตัวไปยัง POI ทั้ง 367 แห่ง และเขต กทม. ทั้ง 50 เขต

---

## 5. Component 2: Data Science & Predictive Modeling

ดำเนินการใน `src/analyze_and_model.py` ครอบคลุม 4 การวิเคราะห์หลัก:

### 5.1 การจัดกลุ่มกล้องตามพฤติกรรมเชิงพื้นที่–เวลา (K-Means Clustering + PCA)
นำโปรไฟล์จราจร 48 มิติ (24 ชม. วันธรรมดา + 24 ชม. วันหยุด) ของกล้องทั้ง 100 ตัว มาจัดกลุ่มด้วย K-Means (`k = 4`) และลดมิติด้วย PCA ได้กลุ่มพฤติกรรม 4 รูปแบบชัดเจน:

| กลุ่มกล้อง (Camera Archetype) | จำนวนกล้อง | Traffic เฉลี่ย | เช้าเร่งด่วน (07–09) | เย็นเร่งด่วน (16–19) | สถานีรถไฟฟ้าใน 1 กม. |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **High-Density CBD Core** | 10 | **45.68** | 38.77 | **60.68** | 1.40 |
| **Morning Commuter Corridor** | 26 | 38.33 | 32.11 | 55.21 | 1.46 |
| **Evening & Commercial Arterial** | 39 | 32.79 | 22.96 | 53.44 | **2.31** |
| **Balanced Urban Connector** | 25 | 29.15 | 21.05 | 47.09 | 0.96 |

### 5.2 การทดสอบสมมติฐานทางสถิติ (Weather, Temporal & Air Quality)
- **ผลกระทบของฝนตก (Rain vs. Dry):**
  - ภาพรวม: แห้ง **32.50** vs. ฝนตก **36.85** (**เพิ่มขึ้น +4.35 จุด หรือ +13.4%**, Welch *t* = 11.49, *p* < 0.0001; Mann-Whitney *p* < 0.0001)
  - ช่วงเร่งด่วน: แห้ง **39.61** vs. ฝนตก **44.31** (**เพิ่มขึ้น +4.70 จุด**)
  - แสงสะท้อนบนถนนเปียก (`glare_ratio`): เพิ่มขึ้นจาก `0.01123` เป็น `0.01215` (**+8.2%**)
- **วันธรรมดา vs. วันหยุด:** วันธรรมดาเฉลี่ย **35.71** สูงกว่าวันหยุด **31.97** (**+3.74 จุด หรือ +11.7%**, *p* < 0.0001) โดยชั่วโมงที่รถติดสูงสุดคือ **19:00 น. (73.22)** และโล่งสุดคือ **06:00 น. (21.40)**
- **ความสัมพันธ์ระหว่างจราจรและคุณภาพอากาศ (ระดับเมืองรายชั่วโมง):**

| สารมลพิษ | Pearson *r* (ชั่วโมงเดียวกัน) | *p*-value | Lag +1 ชม. (Traffic *t* → มลพิษ *t*+1) |
| :--- | :---: | :---: | :---: |
| **Carbon Monoxide (CO)** | **+0.5365** | < 0.0001 | **+0.5614** |
| **Nitrogen Dioxide (NO₂)** | **+0.5012** | < 0.0001 | **+0.5047** |
| **PM2.5** | **+0.4246** | 0.000003 | +0.3573 |

### 5.3 โมเดลพยากรณ์ความหนาแน่นจราจร (Predictive Modeling)
แบ่งชุดข้อมูลแบบ **Strict Temporal Split** เพื่อป้องกัน Data Leakage (Train: 25–29 ส.ค. จำนวน 5,094 แถว | Test: 30–31 ส.ค. จำนวน 3,082 แถว) โดยใช้ฟีเจอร์เวลา, ค่าจราจรย้อนหลัง (`lag 1h, 2h, 24h`), ค่าฐานรายกล้อง–ชั่วโมงจากชุด train, สภาพอากาศ, คุณภาพอากาศ และระยะห่าง POI:

| โมเดล | MAE | RMSE | R² (Test Set) |
| :--- | :---: | :---: | :---: |
| Ridge Regression (Linear Baseline) | 15.381 | 21.047 | 0.0147 |
| HistGradientBoosting Regressor | 12.411 | 15.676 | 0.4534 |
| **Random Forest Regressor (Best)** | **12.139** | **15.338** | **0.4767** |

โมเดลแบบ Non-linear (Random Forest) ทำผลงานได้ดีกว่า Linear Baseline อย่างชัดเจน โดยฟีเจอร์ที่สำคัญที่สุดจาก Permutation Importance คือ `cam_hour_baseline`, `traffic_lag_1h`, `traffic_lag_24h`, และ `relative_humidity_2m`

### 5.4 การตรวจจับเหตุการณ์รถติดผิดปกติ (Anomaly Detection)
คำนวณค่าเบี่ยงเบนมาตรฐานจากค่าเฉลี่ยปกติของแต่ละกล้องในแต่ละชั่วโมง (`anomaly_z >= 2.0` และ `traffic_index >= 70`) ตรวจพบเหตุรถติดผิดปกติทั้งหมด **51 เหตุการณ์** เช่น **แยกสีลม–นราธิวาส (กล้อง 604)** ในคืนวันจันทร์ที่ 31 ส.ค. เวลา 19:00–20:00 น. ที่เกิดฝนตกปรอยๆ ส่งผลให้ Traffic Index พุ่งขึ้นถึง **92.63** และ **75.64** (เทียบค่าปกติ 39.05, Z = 2.25)

---

## 6. Component 3: Interactive BI Dashboard (`app.py`)

พัฒนาด้วย **Streamlit + Plotly** แบ่งเป็น **5 แท็บ** พร้อมตัวกรองโซน กทม. และประเภทวัน (วันธรรมดา/วันหยุด):
1. **Spatial Map & Overview:** แผนที่ กทม. แบบ Interactive พร้อม Slider เลื่อนดูความหนาแน่นจราจรรายชั่วโมง (00:00–23:00), เลือกสีตาม Traffic Index / Cluster / Urban Zone และตารางจัดอันดับ 5 กล้องที่รถติดที่สุด
2. **Temporal, Weather & Air Quality:** กราฟเปรียบเทียบ 24 ชม. วันธรรมดา–วันหยุด, Heatmap 7 วัน × 24 ชม., กราฟผลกระทบของฝน และกราฟ 2 แกนเทียบ Traffic Index กับ `NO₂ / PM2.5 / CO`
3. **Camera Archetypes & POIs:** โปรไฟล์ 4 กลุ่มกล้อง, กราฟ 2D PCA Scatter, กราฟเปรียบเทียบความหนาแน่น POI ในรัศมี 1 กม. และกราฟประชากร 12 เขตหนาแน่นสุดจาก Wikipedia
4. **Predictive Model & Anomalies:** ตารางเปรียบเทียบโมเดล, Feature Importance, กราฟ Actual vs. Predicted เลือกดูได้รายกล้อง, ตาราง 51 เหตุรถติดผิดปกติ และ Camera Health Monitor (กล้องที่ภาพค้าง/เสียบ่อย)
5. **CCTV Visual Proof:** เลือกกล้องใดก็ได้จาก 100 กล้อง เพื่อแสดง **ภาพ CCTV จริง 3 ระดับ (Low / Moderate / Peak Traffic)** เทียบกับค่า Traffic Index เพื่อพิสูจน์ความแม่นยำของระบบ Computer Vision

---

## 7. Component 4: ข้อค้นพบเชิงลึกและข้อเสนอแนะ (Key Insights & Recommendations)

1. **ระบบเตือนภัยและปรับสัญญาณไฟเชิงรุกเมื่อฝนตก:** เนื่องจากฝนตกทำให้จราจรติดขัดเพิ่มขึ้นทันที **+13.4%** (และช่วงเร่งด่วนเพิ่ม +4.7 จุด) หน่วยงานจราจรสามารถเชื่อม API พยากรณ์ฝนล่วงหน้าเพื่อปรับรอบสัญญาณไฟในกลุ่ม *High-Density CBD Core* และ *Thonburi* (โซนที่ค่าเฉลี่ยรถติดสูงสุด 36.68) ได้ทันที
2. **การคาดการณ์คุณภาพอากาศล่วงหน้า ~1 ชั่วโมง:** ความสัมพันธ์แบบ Lag +1 ชม. ที่สูงระหว่างจราจรกับ `CO (r = +0.561)` และ `NO₂ (r = +0.505)` ชี้ว่าข้อมูล CCTV แบบ Real-time สามารถใช้เป็นสัญญาณเตือนล่วงหน้า (Leading Indicator) สำหรับการสะสมของมลพิษในเมืองได้
3. **การบำรุงรักษากล้อง CCTV อัตโนมัติ (Predictive Maintenance):** Pipeline สามารถระบุกล้องที่มีปัญหาภาพเสีย (504 ภาพ) และภาพค้าง (585 ภาพ) ได้โดยอัตโนมัติ ช่วยลดภาระการตรวจสอบด้วยคนของศูนย์ควบคุม กทม.

---

## 8. ข้อจำกัดและแนวทางพัฒนาต่อยอด (Limitations & Future Work)
- **ข้อจำกัด:** ข้อมูลครอบคลุมระยะเวลา 7 วัน (1 สัปดาห์) ซึ่งยังไม่เห็นความผันผวนตามฤดูกาลหรือวันหยุดนักขัตฤกษ์ และการใช้ Background Subtraction บน CPU วัดเป็นดัชนีความหนาแน่นรวม ไม่ได้แยกประเภทยานพาหนะ (รถยนต์ vs. รถจักรยานยนต์ vs. รถบรรทุก)
- **แนวทางต่อยอด:** นำโมเดล Object Detection น้ำหนักเบา (เช่น YOLOv8n / ONNX) มารันบน GPU เพื่อนับแยกประเภทยานพาหนะ และเชื่อมต่อ BMA CCTV Live Feed เพื่อพยากรณ์จราจรแบบ Real-time
