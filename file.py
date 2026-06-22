# %%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("placement.csv")

df= df.iloc[:,1:]

#print(df.head())

plot = plt.scatter(df['cgpa'],df['iq'])
plt.show()



#plt.savefig('scatter_plot.png') 
print("Plot successfully saved as scatter_plot.png")
