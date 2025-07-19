# Machine Learning Model Checkpoints

This directory contains serialised `.pkl` model checkpoints generated during cross-validation training:

- `Best_Liver_Disease_Model.pkl`: Serialized top-performing classifier checkpoint (joblib artifact).

To load the model in Python:
```python
import joblib
model = joblib.load("models/Best_Liver_Disease_Model.pkl")
```
