import pandas as pd

# 원본 파일 로드
df = pd.read_csv("dataset/GaltonFamilies.csv")

# dataframe 에서 사용하는 type 으로 자동 변환
df = df.convert_dtypes()

# 훈련에 사용할 컬럼 선택
selected_columns = ['father', 'mother', 'gender', 'childHeight']
df = df[selected_columns]

# 가공된 DataFrame 을 csv로 저장
df.to_csv('dataset/Galton_preprocessed.csv')
