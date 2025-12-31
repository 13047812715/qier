import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import pickle

# 1. 读取数据并转成中文映射
df = pd.read_csv("https://raw.githubusercontent.com/allisonhorst/palmerpenguins/master/inst/extdata/penguins.csv",
                 encoding="latin-1")
df = df.dropna()

# 英文转中文（和前端选项对应）
island_map = {"Torgersen": "托尔森岛", "Biscoe": "比斯科群岛", "Dream": "德里姆岛"}
sex_map = {"male": "雄性", "female": "雌性"}
df["island"] = df["island"].map(island_map)
df["sex"] = df["sex"].map(sex_map)

# 2. 手动构造特征（和前端输入一致）
def encode_features(row):
    island_biscoe = 1 if row['island'] == '比斯科群岛' else 0
    island_dream = 1 if row['island'] == '德里姆岛' else 0
    island_torgerson = 1 if row['island'] == '托尔森岛' else 0
    sex_male = 1 if row['sex'] == '雄性' else 0
    sex_female = 1 if row['sex'] == '雌性' else 0
    return [row['bill_length_mm'], row['bill_depth_mm'],
            row['flipper_length_mm'], row['body_mass_g'],
            island_dream, island_torgerson, island_biscoe,
            sex_male, sex_female]

X = pd.DataFrame([encode_features(row) for _, row in df.iterrows()],
                 columns=['bill_length_mm', 'bill_depth_mm', 'flipper_length_mm', 'body_mass_g',
                          'island_dream', 'island_torgerson', 'island_biscoe',
                          'sex_male', 'sex_female'])

y = df['species']

# 3. 标签编码
le = LabelEncoder()
y_encoded = le.fit_transform(y)

# 4. 保存物种映射
species_mapper = {i: name for i, name in enumerate(le.classes_)}
with open("output_uniques.pkl", "wb") as f:
    pickle.dump(species_mapper, f)

# 5. 训练模型
X_train, X_test, y_train, y_test = train_test_split(X, y_encoded, test_size=0.2, random_state=42)
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# 6. 保存模型
with open("rfc_model.pkl", "wb") as f:
    pickle.dump(model, f)

print("✅ 模型训练完成！特征列顺序：", X.columns.tolist())
