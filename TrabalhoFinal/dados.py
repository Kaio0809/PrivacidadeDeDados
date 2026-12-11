import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

try:
    from sklearn.datasets import fetch_california_housing
    houses = fetch_california_housing(as_frame=True)

    X = houses.data    
    y = houses.target
    df = houses.frame
except (ImportError, OSError) as erro:
    # Fiz esse try except por que o sklearn estava apresentando instabilidade...
    print(f'Erro ao carregar pelo Scikit-learn: {erro}')
    df = pd.read_csv('datasets/california_housing.csv')
    X = df.drop(columns=['MedHouseVal'])
    y = df['MedHouseVal']

with open('resultados/dados.txt', 'w', encoding='utf-8') as f:
    f.write('Dados - California Housing\n\n')
    f.write(f'X -> Shape: {X.shape}\n{X.head(5)}\n\ny -> Shape: {y.shape}\n{y.head(5)}')


# Limites Públicos

minimo = pd.Series({
    'MedInc': 0,
    'HouseAge': 0,
    'AveRooms': 3,
    'AveBedrms': 0,
    'Population': 2,
    'AveOccup': 1,
    'Latitude': 32.5,
    'Longitude': -124.5,
    'MedHouseVal': 2
})
maximo = pd.Series({
    'MedInc': 15,
    'HouseAge': 50,
    'AveRooms': 100,
    'AveBedrms': 50,
    'Population': 2500,
    'AveOccup': 20,
    'Latitude': 42,
    'Longitude': -114,
    'MedHouseVal': 8
})

X_clipping = X.clip(lower=minimo, upper=maximo, axis=1)
X_normalizado = (X_clipping - minimo) / (maximo - minimo)

X_clipping.to_csv('datasets/X_Clipping.csv',index=False)
X_normalizado.to_csv('datasets/X_Normalizado.csv', index=False)
y.to_csv('datasets/target.csv', index=False)



# Análise Exploratória

with open('resultados/analiseExploratoria.txt', 'w', encoding='utf-8') as ae:
    ae.write('Análise Exploratória\n\n')
    ae.write(f'X \n{X.describe()}\n\ny \n{y.describe()}')

plt.figure()
sns.histplot(X["MedInc"], bins=30, kde=True, color="blue", edgecolor="grey")
plt.title("Distribuição MedInc")
plt.xlabel("Renda Mediana")
plt.ylabel("Frequência")
plt.savefig('graficos/histMedInc.png')

plt.figure()
sns.histplot(X["HouseAge"], bins=20, kde=True, color="blue", edgecolor="grey")
plt.title("Distribuição HouseAge")
plt.xlabel("Idade da Casa")
plt.ylabel("Frequência")
plt.savefig('graficos/histHouseAge.png')

plt.figure()
sns.histplot(X["AveRooms"], bins=30, kde=True, color="blue", edgecolor="grey")
plt.title("Distribuição AveRooms")
plt.xlabel("Cômodos em Média")
plt.ylabel("Frequência")
plt.savefig('graficos/histAveRooms.png')

plt.figure()
sns.histplot(X["AveBedrms"], bins=30, kde=True, color="blue", edgecolor="grey")
plt.title("Distribuição AveBedrms")
plt.xlabel("Quartos em Média")
plt.ylabel("Frequência")
plt.savefig('graficos/histAvebedrms.png')

plt.figure()
sns.histplot(X["Population"], bins=30, kde=True, color="blue", edgecolor="grey")
plt.title("Distribuição Population")
plt.xlabel("População")
plt.ylabel("Frequência")
plt.savefig('graficos/histPopulation.png')

plt.figure()
sns.histplot(X["AveOccup"], bins=20, kde=True, color="blue", edgecolor="grey")
plt.title("Distribuição AveOccup")
plt.xlabel("Ocupantes por Dominicílio em Média")
plt.ylabel("Frequência")
plt.savefig('graficos/histAveOccup.png')

plt.figure()
sns.histplot(X["Latitude"], bins=30, kde=True, color="blue", edgecolor="grey")
plt.title("Distribuição Latitude")
plt.xlabel("Latitude")
plt.ylabel("Frequência")
plt.savefig('graficos/histLatitude.png')

plt.figure()
sns.histplot(X["Longitude"], bins=30, kde=True, color="blue", edgecolor="grey")
plt.title("Distribuição Longitude")
plt.xlabel("Longitude")
plt.ylabel("Frequência")
plt.savefig('graficos/histLongitude.png')

plt.figure()
sns.histplot(y, bins=35, kde=True, color="blue", edgecolor="grey")
plt.title("Distribuição MedHouseVal")
plt.xlabel("Valor Média das Casas (x100mil)")
plt.ylabel("Frequência")
plt.savefig('graficos/histMedHouseVal.png')

corr = df.corr()

plt.figure(figsize=(10, 8))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1, square=True)
plt.title("Matriz de correlação")
plt.tight_layout()
plt.savefig("graficos/matriz_correlacao.png")
plt.close()
