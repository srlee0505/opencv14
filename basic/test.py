import pandas as pd

df = pd.read_csv("dataset/student.csv")

methods = []
attributes = []

for name in dir(df):
    if name.startswith("_") :
        continue
    
    try :
        attr = getattr(df, name)
    except Exception as e :
        continue
    
    if callable(attr) :
        methods.append(name)
    else :
        attributes.append(name)