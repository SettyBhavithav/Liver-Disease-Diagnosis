# Indian Liver Patient Dataset (ILPD)

`Dataset.csv` contains clinical diagnostic indicators from patient electronic health records used to predict the presence of liver disease.

## 📋 Feature Descriptions & Clinical Normal Ranges

| Feature Name in CSV | Clinical Measure | Standard Normal Range | Unit | Diagnostic Significance |
| :--- | :--- | :--- | :--- | :--- |
| **`Age of the patient`** | Patient Age | -- | Years | Age baseline for hepatic risk assessment. |
| **`Gender`** | Biological Gender | 1 = Male, 2 = Female | Code | Gender demographic. |
| **`Total Bilirubin`** | Serum Total Bilirubin | $0.1 - 1.2$ | mg/dL | High levels indicate jaundice or liver dysfunction. |
| **`Direct Bilirubin`** | Conjugated Bilirubin | $0.0 - 0.3$ | mg/dL | Measures liver excretion capability. |
| **`Alkphos Alkaline Phosphotase`** | Alkaline Phosphatase (ALP) | $44 - 147$ | IU/L | Elevated in bile duct obstruction or liver pathology. |
| **`Sgpt Alamine Aminotransferase`** | Alanine Transaminase (ALT/SGPT) | $7 - 56$ | U/L | Primary marker of acute hepatic cell damage. |
| **`Sgot Aspartate Aminotransferase`** | Aspartate Transaminase (AST/SGOT) | $10 - 40$ | U/L | Marker of liver and cardiac cellular injury. |
| **`Total Protiens`** | Total Serum Protein | $6.0 - 8.3$ | g/dL | Assesses synthetic function of the liver. |
| **`ALB Albumin`** | Serum Albumin | $3.5 - 5.0$ | g/dL | Synthesized by liver; low levels signal chronic liver failure. |
| **`A/G Ratio Albumin and Globulin Ratio`** | Albumin-to-Globulin Ratio | $1.1 - 2.5$ | Ratio | Ratio shift indicates cirrhosis or chronic hepatitis. |
| **`Result`** | Diagnostic Target Class | `1`: Liver Patient, `0`: Healthy | Binary | Primary classification label. |

---

## 🔍 Data Characteristics
- **Total Records**: 43,280 patient records
- **Class Distribution**: Imbalanced clinical distribution (requires SMOTE/Weighted Loss during training)
- **Missing Values**: Handled via median imputation for `A/G Ratio`
