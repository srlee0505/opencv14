import pandas as pd

df = pd.read_csv("dataset/train.csv")
print(df.info())

df = df.convert_dtypes()
print(df.info())

# 결측치 처리
# 1. 숫자형 데이터의 결측치는 중앙값으로 대체
df['Age'] = df['Age'].fillna(df['Age'].median())

# 2. 범주형 데이터의 결측치는 최빈값으로 대체
df['Embarked'] = df['Embarked'].fillna(df['Embarked'].mode()[0])

# 3. 결측치가 너무 많은 경우 삭제
df = df.drop(columns=['Cabin'])

print(df.info())
print(df['Age'].describe())

Q1 = df['Age'].quantile(0.25)
Q3 = df['Age'].quantile(0.75)

IQR = Q3 - Q1

lower = Q1 - 1.5 * IQR
upper = Q3 + 1.5 * IQR

df = df[(df['Age'] >= lower) & (df['Age'] <= upper)]

print(df['Age'].describe())

# 훈련에 사용할 컬럼 선택
selected_columns = ['Survived', 'Pclass', 'Sex', 'Age', 
                     'SibSp', 'Parch', 'Fare', 'Embarked']

# 파생변수 추가
df = df[selected_columns]
df['FamilySize'] = df['SibSp'] + df['Parch'] + 1

df.info()
print(df.head(10))
df.to_csv("dataset/titanic_preprocessed.csv")