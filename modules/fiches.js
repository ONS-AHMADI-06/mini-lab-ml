/* =====================================================================
   Fiches des algorithmes : textes des 3 cartes (données, modèle, résultat),
   noms des grandes étapes de l'animation et code Python (scikit-learn).
===================================================================== */
window.FICHES = (() => {
  const f = (v, d = 2) => (Math.abs(v) < 0.5 * 10 ** -d ? 0 : v).toFixed(d).replace('.', ',').replace('-', '−');
  const last = M => M.steps[M.steps.length - 1].h;
  return {
  /* ------------------------- RÉGRESSION ------------------------- */
  uni: {
    data: `<p>Chaque point représente un étudiant :</p><ul><li><b>x</b> : heures d'étude par semaine</li><li><b>y</b> : sa note sur 20</li></ul>`,
    eq: 'ŷ = w·x + b',
    model: `<ul><li><b>w</b> : la pente (effet d'une heure d'étude sur la note)</li><li><b>b</b> : la note estimée sans étude</li><li>On cherche w et b qui rendent l'<b>erreur (MSE)</b> la plus petite.</li></ul>`,
    res: M => M.div ? last(M) : `Chaque heure d'étude en plus augmente la note d'environ <b>${f(M.L.w)} point</b>. Le modèle explique <b>${Math.round(M.r2 * 100)} %</b> des variations des notes (R² = ${f(M.r2)}).`,
    table: M => [["x : heures d'étude", 'y : note /20'], M.pts.map(p => [p.x, p.y])],
    code: `import numpy as np
from sklearn.linear_model import LinearRegression

# x : heures d'étude, y : note sur 20
X = np.array([[2], [4], [5], [7], [9]])
y = np.array([8.1, 10.5, 11.2, 13.9, 16.0])

model = LinearRegression()
model.fit(X, y)                      # apprentissage

print("w =", model.coef_[0])         # pente
print("b =", model.intercept_)       # ordonnée à l'origine
print("R² =", model.score(X, y))
print("note prédite pour 8 h :", model.predict([[8]])[0])`,
  },
  multi: {
    data: `<p>Chaque point est un appartement :</p><ul><li><b>x₁</b> : surface (m²)</li><li><b>x₂</b> : distance au centre (km)</li><li><b>y</b> : prix (k€)</li></ul>`,
    eq: 'ŷ = w₁x₁ + w₂x₂ + b',
    model: `<ul><li>Avec 2 variables, le modèle est un <b>plan</b> dans l'espace 3D.</li><li>Un poids par variable : son <b>signe</b> dit si elle fait monter ou baisser le prix.</li><li>On <b>normalise</b> les variables pour les comparer.</li></ul>`,
    labels: ['Afficher les données', 'Normaliser les variables', "Plan de départ et erreurs", 'Calculer le gradient', 'Ajuster le plan'],
    repeat: 'Répéter jusqu\'à convergence', finalLabel: 'Interpréter les poids',
    table: M => [['x₁ : surface (m²)', 'x₂ : distance (km)', 'y : prix (k€)'], M.pts.map(p => [p.s, p.d, p.y])],
    code: `import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression

# x1 : surface (m²), x2 : distance au centre (km), y : prix (k€)
X = np.array([[45, 12], [80, 3], [120, 8], [60, 1], [150, 15]])
y = np.array([ 70, 160, 170, 120, 165])

X_norm = StandardScaler().fit_transform(X)   # normalisation
model = LinearRegression().fit(X_norm, y)

print("poids w1, w2 :", model.coef_)   # + surface, − distance
print("biais b :", model.intercept_)
print("R² :", model.score(X_norm, y))`,
  },
  poly: {
    data: `<ul><li>Des points qui suivent une relation <b>courbe</b>.</li><li><b>Points bleus</b> : entraînement.</li><li><b>Points jaunes</b> : test (jamais vus pendant l'apprentissage).</li></ul>`,
    eq: 'ŷ = w₀ + w₁x + w₂x² + …',
    model: `<ul><li>On crée de nouvelles variables <b>x², x³…</b> puis on fait une régression linéaire.</li><li>Le <b>degré d</b> règle la souplesse de la courbe.</li><li>Trop faible : sous-apprentissage. Trop fort : sur-apprentissage.</li></ul>`,
    labels: ['Afficher les données', 'Créer x², x³, …', 'Degré trop faible', 'Bon degré', 'Degré trop élevé'],
    finalLabel: 'Choisir le meilleur degré',
    code: `import numpy as np
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error

x = np.linspace(-1, 1, 30).reshape(-1, 1)
y = np.sin(3 * x).ravel() + np.random.normal(0, 0.2, 30)
X_tr, X_te, y_tr, y_te = train_test_split(x, y, test_size=0.3)

for d in [1, 3, 12]:                         # degrés testés
    model = make_pipeline(PolynomialFeatures(d), LinearRegression())
    model.fit(X_tr, y_tr)
    print(d, mean_squared_error(y_te, model.predict(X_te)))`,
  },
  ridge: {
    data: `<ul><li>Les mêmes points courbes que la régression polynomiale.</li><li>Un polynôme de <b>degré élevé</b> qui sur-apprend.</li><li>Points jaunes : test.</li></ul>`,
    eq: 'J = MSE + α·pénalité',
    model: `<ul><li><b>Ridge (L2)</b> : pénalité α·Σwⱼ², réduit tous les coefficients.</li><li><b>Lasso (L1)</b> : pénalité α·Σ|wⱼ|, peut mettre des coefficients à <b>zéro</b>.</li><li><b>α</b> règle la force de la pénalité.</li></ul>`,
    labels: ['Modèle qui sur-apprend', 'Petite pénalité α', 'Bon compromis', 'Pénalité trop forte'],
    finalLabel: 'Choisir le meilleur α',
    code: `from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.linear_model import Ridge, Lasso
from sklearn.pipeline import make_pipeline

for alpha in [0.0001, 0.01, 0.1, 1, 10]:
    ridge = make_pipeline(PolynomialFeatures(12), StandardScaler(), Ridge(alpha=alpha))
    lasso = make_pipeline(PolynomialFeatures(12), StandardScaler(), Lasso(alpha=alpha))
    ridge.fit(X_tr, y_tr)
    lasso.fit(X_tr, y_tr)
    print(alpha, ridge.score(X_te, y_te), lasso.score(X_te, y_te))

# Lasso : nombre de coefficients mis à zéro
print((lasso[-1].coef_ == 0).sum())`,
  },
  cmpReg: {
    data: `<ul><li><b>Les mêmes données</b> pour tous les modèles.</li><li>Points jaunes : test, pour juger chaque modèle sur des points nouveaux.</li></ul>`,
    eq: 'critère : MSE test',
    model: `<ul><li>5 modèles : linéaire, polynomiale (degré 3 et 12), Ridge, Lasso.</li><li>Le meilleur modèle a la plus petite <b>erreur de test</b>, pas d'entraînement.</li></ul>`,
    labels: ['Mêmes données pour tous', 'Entraîner chaque modèle', 'Classement final'],
    code: `from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import mean_squared_error

models = {
    "Linéaire": LinearRegression(),
    "Polynomiale d=3": make_pipeline(PolynomialFeatures(3), LinearRegression()),
    "Polynomiale d=12": make_pipeline(PolynomialFeatures(12), LinearRegression()),
    "Ridge": make_pipeline(PolynomialFeatures(12), StandardScaler(), Ridge(alpha=0.1)),
    "Lasso": make_pipeline(PolynomialFeatures(12), StandardScaler(), Lasso(alpha=0.01)),
}
for name, m in models.items():
    m.fit(X_tr, y_tr)
    print(name, mean_squared_error(y_te, m.predict(X_te)))`,
  },
  /* ------------------------- CLASSIFICATION ------------------------- */
  knn: {
    data: `<ul><li>Des points dont on connaît la <b>classe</b> (couleur).</li><li><b>x₁, x₂</b> : deux mesures de chaque point.</li><li>★ : un <b>nouveau point</b> à classer (cliquez sur le graphique pour le déplacer).</li></ul>`,
    eq: 'k voisins → vote',
    model: `<ul><li>KNN n'apprend rien à l'avance : il garde les données en mémoire.</li><li>Pour un nouveau point, il prend les <b>k plus proches voisins</b>.</li><li>La classe majoritaire chez les voisins gagne le <b>vote</b>.</li></ul>`,
    labels: ['Afficher les données', 'Calculer les distances', 'Garder les k voisins', 'Vote majoritaire', 'Frontière de décision'],
    code: `from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split

X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3)

knn = KNeighborsClassifier(n_neighbors=5, metric="euclidean")
knn.fit(X_tr, y_tr)                  # mémorise les points

print("classe du nouveau point :", knn.predict([[0.2, -0.4]]))
print("précision sur le test :", knn.score(X_te, y_te))`,
  },
  tree: {
    data: `<ul><li>Des points de plusieurs <b>classes</b>.</li><li><b>x₁, x₂</b> : deux mesures de chaque point.</li></ul>`,
    eq: 'question : xⱼ ≤ seuil ?',
    model: `<ul><li>L'arbre pose des <b>questions simples</b> pour découper le plan.</li><li>Il choisit la question qui rend les groupes les plus <b>purs</b> (indice de Gini).</li><li>Chaque <b>feuille</b> donne une classe.</li></ul>`,
    labels: ['Afficher les données', 'Chercher la meilleure question', "Couper l'espace", 'Feuilles et classes', 'Prédire un nouveau point'],
    repeat: 'Répéter sur chaque région',
    code: `from sklearn.tree import DecisionTreeClassifier, export_text

tree = DecisionTreeClassifier(criterion="gini", max_depth=3, min_samples_leaf=3)
tree.fit(X_tr, y_tr)

print(export_text(tree, feature_names=["x1", "x2"]))   # les questions
print("précision :", tree.score(X_te, y_te))
print("prédiction :", tree.predict([[0.3, 0.5]]))`,
  },
  svm: {
    data: `<ul><li>Deux classes : <b>+1</b> (bleu) et <b>−1</b> (rose).</li><li><b>x₁, x₂</b> : deux mesures de chaque point.</li></ul>`,
    eq: 'w·x + b = 0',
    model: `<ul><li>Le SVM cherche la frontière avec la <b>plus grande marge</b>.</li><li>Seuls les points sur la marge comptent : les <b>vecteurs de support</b>.</li><li><b>C</b> règle la tolérance aux erreurs ; le <b>noyau</b> permet des frontières courbes.</li></ul>`,
    labels: ['Afficher les données', 'Idée de la marge', 'Entraînement', 'Vecteurs de support', 'Astuce du noyau'],
    code: `from sklearn.svm import SVC

svm = SVC(kernel="linear", C=1.0)      # ou kernel="rbf", gamma=4
svm.fit(X_tr, y_tr)

print("vecteurs de support :", len(svm.support_vectors_))
print("w =", svm.coef_, " b =", svm.intercept_)
print("précision :", svm.score(X_te, y_te))`,
  },
  compare: {
    data: `<ul><li><b>Les mêmes données</b> pour les 5 classifieurs.</li><li>30 % des points (contour foncé) sont gardés pour le <b>test</b>.</li></ul>`,
    eq: 'critère : précision test',
    model: `<ul><li>Régression logistique, KNN, arbre de décision, SVM (RBF), réseau de neurones.</li><li>Chaque carte montre la <b>frontière</b> apprise.</li><li>On classe les modèles selon la <b>précision de test</b>.</li></ul>`,
    labels: ['Mêmes données pour tous', 'Entraîner chaque modèle', 'Classement final'],
    code: `from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier

models = {
    "Logistique": LogisticRegression(),
    "KNN": KNeighborsClassifier(5),
    "Arbre": DecisionTreeClassifier(max_depth=4),
    "SVM RBF": SVC(kernel="rbf"),
    "Réseau de neurones": MLPClassifier(hidden_layer_sizes=(8,), max_iter=2000),
}
for name, m in models.items():
    m.fit(X_tr, y_tr)
    print(name, m.score(X_te, y_te))`,
  },
  nn: {
    data: `<ul><li><b>Étapes 1 à 4</b> : un seul exemple (x₁, x₂) dont la bonne réponse est <b>y = 1</b>.</li><li><b>Étape 5</b> : tout un jeu de données à deux classes (bleu = 1, rose = 0).</li></ul>`,
    eq: 'ŷ = σ(Σ vⱼ·hⱼ + b)',
    model: `<ul><li><b>Entrées</b> → <b>couche cachée</b> → <b>sortie</b>.</li><li>Chaque neurone fait une <b>somme pondérée</b> puis une <b>activation</b>.</li><li>La <b>rétropropagation</b> calcule le gradient de chaque poids pour corriger l'erreur.</li></ul>`,
    labels: ['Propagation avant', "Calculer l'erreur", 'Rétropropagation', 'Mettre à jour les poids', 'Entraîner sur des données', 'Résultat'],
    table: M => [['x₁', 'x₂', 'classe y'], M.pts.map(p => [p.x[0], p.x[1], p.y])],
    code: `from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split

X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3)

# 2 entrées → 4 neurones cachés (tanh) → 1 sortie (sigmoïde)
mlp = MLPClassifier(hidden_layer_sizes=(4,), activation="tanh",
                    learning_rate_init=0.3, max_iter=900)
mlp.fit(X_tr, y_tr)              # propagation + rétropropagation

print("précision :", mlp.score(X_te, y_te))
print("poids couche cachée :", mlp.coefs_[0])
print("courbe de perte :", mlp.loss_curve_[:5])`,
  },
  /* ------------------------- NON SUPERVISÉ ------------------------- */
  kmeans: {
    data: `<ul><li>Des points <b>sans étiquette</b> : on ne connaît pas leur groupe.</li><li><b>x₁, x₂</b> : deux mesures de chaque point.</li></ul>`,
    eq: 'k groupes',
    model: `<ul><li>On place <b>k centres</b> (✕).</li><li>Chaque point rejoint le <b>centre le plus proche</b>.</li><li>Chaque centre se déplace au <b>milieu</b> de son groupe, et on recommence.</li></ul>`,
    labels: ['Afficher les données', 'Affecter au centre le plus proche', 'Recalculer les centres', 'Convergence', 'Choisir k (méthode du coude)'],
    repeat: "Répéter jusqu'à stabilité",
    code: `from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

km = KMeans(n_clusters=4, init="k-means++", n_init=10)
labels = km.fit_predict(X)

print("centres :", km.cluster_centers_)
print("inertie :", km.inertia_)
print("silhouette :", silhouette_score(X, labels))

# méthode du coude : inertie pour k = 1 à 8
print([KMeans(k, n_init=10).fit(X).inertia_ for k in range(1, 9)])`,
  },
  hier: {
    data: `<ul><li>Des points <b>sans étiquette</b>.</li><li>Au départ, <b>chaque point</b> est son propre groupe.</li></ul>`,
    eq: 'fusionner les 2 plus proches',
    model: `<ul><li>À chaque étape, on <b>fusionne</b> les deux groupes les plus proches.</li><li>Le <b>dendrogramme</b> garde la trace des fusions.</li><li>On <b>coupe</b> le dendrogramme pour obtenir k groupes.</li></ul>`,
    labels: ['Afficher les données', 'Fusions successives', 'Couper le dendrogramme'],
    code: `from sklearn.cluster import AgglomerativeClustering
from scipy.cluster.hierarchy import linkage, dendrogram
import matplotlib.pyplot as plt

hc = AgglomerativeClustering(n_clusters=2, linkage="single")
labels = hc.fit_predict(X)
print(labels)

Z = linkage(X, method="single")      # historique des fusions
dendrogram(Z)
plt.show()`,
  },
  dbscan: {
    data: `<ul><li>Des points <b>sans étiquette</b>, de forme quelconque.</li><li>Quelques points isolés (bruit).</li></ul>`,
    eq: 'ε et minPts',
    model: `<ul><li>Un point est <b>cœur</b> s'il a au moins minPts voisins à distance ε.</li><li>Les groupes se <b>propagent</b> de voisin en voisin.</li><li>Les points isolés sont du <b>bruit</b>.</li></ul>`,
    labels: ['Afficher les données', 'Voisinage ε', 'Propager les groupes', 'Repérer le bruit', 'Résultat'],
    code: `from sklearn.cluster import DBSCAN

db = DBSCAN(eps=0.12, min_samples=4)
labels = db.fit_predict(X)

n_groupes = len(set(labels)) - (1 if -1 in labels else 0)
print("groupes :", n_groupes)
print("points de bruit :", list(labels).count(-1))`,
  },
  cmpUns: {
    data: `<ul><li><b>Trois formes</b> de données : groupes ronds, lunes, cercles.</li><li>On connaît les vrais groupes <b>seulement pour noter</b> le résultat.</li></ul>`,
    eq: 'critère : ARI',
    model: `<ul><li>K-means, clustering hiérarchique et DBSCAN sur les mêmes données.</li><li>Note : <b>indice de Rand ajusté</b> (100 % = groupes parfaits).</li></ul>`,
    labels: ['Trois formes de données', 'Appliquer chaque algorithme', 'Bilan'],
    code: `from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.datasets import make_blobs, make_moons, make_circles
from sklearn.metrics import adjusted_rand_score

datasets = {"Ronds": make_blobs(150, centers=4),
            "Lunes": make_moons(150, noise=0.05),
            "Cercles": make_circles(150, factor=0.4, noise=0.03)}
for name, (X, y) in datasets.items():
    for algo in [KMeans(2, n_init=10), AgglomerativeClustering(2, linkage="single"), DBSCAN(eps=0.15)]:
        print(name, type(algo).__name__, adjusted_rand_score(y, algo.fit_predict(X)))`,
  },
  /* ------------------------- RENFORCEMENT ------------------------- */
  qlearn: {
    data: `<ul><li>Un <b>labyrinthe 6 × 6</b> : l'agent part du coin et doit atteindre l'arrivée.</li><li>Récompenses : <b>+100</b> arrivée, <b>−50</b> piège, <b>−5</b> mur, <b>−1</b> par pas.</li></ul>`,
    dataText: "Pas de tableau de données : l'agent apprend en essayant des actions dans le labyrinthe et en recevant des récompenses.",
    eq: 'Q(s,a) ← Q + α[r + γ·max Q′ − Q]',
    model: `<ul><li>La <b>table Q</b> estime la récompense future pour chaque case et chaque direction.</li><li><b>ε</b> : part d'exploration (actions au hasard).</li><li><b>α</b> : vitesse d'apprentissage, <b>γ</b> : importance du futur.</li></ul>`,
    labels: ["L'environnement et la table Q", 'Explorer au hasard', 'Apprendre (épisodes)', 'Politique apprise'],
    code: `import numpy as np

Q = np.zeros((36, 4))                   # 36 cases × 4 directions
alpha, gamma, eps = 0.5, 0.9, 0.3

for episode in range(200):
    s = depart
    while s != arrivee:
        a = np.random.randint(4) if np.random.rand() < eps else Q[s].argmax()
        s2, r = env.step(s, a)          # nouvelle case et récompense
        Q[s, a] += alpha * (r + gamma * Q[s2].max() - Q[s, a])
        s = s2

politique = Q.argmax(axis=1)            # meilleure direction par case`,
  },
  };
})();

/* ---------- Page d'équation de chaque algorithme ----------
   {sym} ou {affiché|sym} : symbole coloré, relié à la ligne « sym » de la liste des variables.
   cost : carte du milieu (t = titre, f = formule, n = explication) ; idea : Données → Apprentissage → Prédiction */
(() => {
  const FR = (a, b) => `<span class="fr"><b>${a}</b><i>${b}</i></span>`;
  const SUM = (top, bot) => `<span class="sm"><small>${top}</small><big>Σ</big><small>${bot}</small></span>`;
  const MSE = (J = 'J', n = 'n') => `{${J}} = ${FR(1, n)}${SUM(n, 'i=1')}(<span class="v">y<sub>i</sub></span> − {ŷ}<sub>i</sub>)²`;
  const I = {
    uni: { but: "Prédire la note d'un étudiant à partir de ses heures d'étude, avec la droite qui fait le moins d'erreurs.",
      eq: '{ŷ} = {w}·{x} + {b}',
      vars: [['ŷ', 'Note prédite (sur 20)'], ['x', "Heures d'étude par semaine"], ['w', "Pente : points gagnés par heure d'étude"], ['b', "Ordonnée à l'origine : note sans étude"], ['J', 'Erreur quadratique moyenne (MSE)']],
      cost: { t: 'La fonction de coût (MSE)', f: MSE(), n: 'Mesure l\'erreur moyenne entre les valeurs réelles y<sub>i</sub> et les valeurs prédites ŷ<sub>i</sub>.' },
      idea: [['🗄️', 'Données', '(x, y)'], ['⚙️', 'Apprentissage', '(w, b)'], ['🎯', 'Prédiction', 'ŷ']] },
    multi: { but: "Prédire le prix d'un appartement à partir de deux informations : sa surface et sa distance au centre.",
      eq: '{ŷ} = {w₁|w}·{x₁} + {w₂|w}·{x₂} + {b}',
      vars: [['ŷ', "Prix prédit de l'appartement (k€)"], ['x₁', 'Surface (m²)'], ['x₂', 'Distance au centre (km)'], ['w', 'Poids w₁, w₂ : effet de chaque variable'], ['b', 'Biais'], ['J', 'Erreur quadratique moyenne (MSE)']],
      cost: { t: 'La fonction de coût (MSE)', f: MSE(), n: 'Le gradient de J indique comment modifier w₁, w₂ et b pour réduire l\'erreur.' },
      idea: [['🗄️', 'Données', '(x₁, x₂, y)'], ['⚙️', 'Apprentissage', '(w₁, w₂, b)'], ['🎯', 'Prédiction', 'ŷ']] },
    poly: { but: 'Suivre une relation courbe, en choisissant le degré qui prédit le mieux des points nouveaux.',
      eq: '{ŷ} = {w₀|w} + {w₁|w}·{x} + {w₂|w}·{x}² + … + {w_d|w}·{x}<sup>{d}</sup>',
      vars: [['ŷ', 'Valeur prédite'], ['x', "Variable d'entrée"], ['w', 'Coefficients du polynôme'], ['d', 'Degré : souplesse de la courbe'], ['J', 'Erreur mesurée sur les points de test']],
      cost: { t: 'La fonction de coût (MSE de test)', f: MSE('J', 'n'), n: 'Calculée sur des points <b>jamais vus</b> : elle révèle le sous- et le sur-apprentissage.' },
      idea: [['🗄️', 'Données', '(x, y)'], ['⚙️', 'Apprentissage', 'w₀ … w_d'], ['🎯', 'Prédiction', 'ŷ']] },
    ridge: { but: 'Éviter le sur-apprentissage en empêchant les coefficients du modèle de devenir trop grands.',
      eq: '{ŷ} = {w₀|w} + {w₁|w}·{x} + … + {w_d|w}·{x}<sup>d</sup>',
      vars: [['ŷ', 'Valeur prédite'], ['x', "Variable d'entrée"], ['w', 'Coefficients (que l\'on veut garder petits)'], ['α', 'Force de la pénalité'], ['J', 'Coût pénalisé à minimiser']],
      cost: { t: 'Le coût pénalisé', f: `{J} = MSE + {α}·${SUM('', 'j')}{w}<sub>j</sub>²`, n: '<b>Ridge (L2)</b> ci-dessus. <b>Lasso (L1)</b> remplace w<sub>j</sub>² par |w<sub>j</sub>| et peut mettre des coefficients à zéro.' },
      idea: [['🗄️', 'Données', '(x, y)'], ['⚙️', 'Apprentissage', 'w avec pénalité α'], ['🎯', 'Prédiction', 'ŷ']] },
    cmpReg: { but: "Trouver le modèle de régression qui fait le moins d'erreurs sur des données qu'il n'a jamais vues.",
      eq: 'meilleur = min {MSE}<sub>test</sub>',
      vars: [['MSE', 'Erreur sur les points de test (jamais vus)']], models: ['Linéaire', 'Polynomiale d = 3', 'Polynomiale d = 12', 'Ridge', 'Lasso'],
      cost: { t: 'Le critère : MSE de test', f: `{MSE}<sub>test</sub> = ${FR(1, 'n')}${SUM('n', 'i=1')}(<span class="v">y<sub>i</sub></span> − ŷ<sub>i</sub>)²`, n: 'Tous les modèles reçoivent les mêmes données ; on compare leur erreur sur le test.' },
      idea: [['🗄️', 'Mêmes données', 'train / test'], ['⚙️', '5 modèles', 'entraînés'], ['🏆', 'Classement', 'MSE test']] },
    knn: { but: 'Classer un nouveau point en regardant la classe de ses voisins les plus proches.',
      eq: '{ŷ} = vote des {k} plus proches voisins',
      vars: [['x′', 'Nouveau point à classer (★)'], ['d', 'Distance euclidienne'], ['k', 'Nombre de voisins qui votent'], ['ŷ', 'Classe prédite']],
      cost: { t: 'La distance', f: `{d}(x, {x′}) = √${SUM('', 'j')}(x<sub>j</sub> − {x′}<sub>j</sub>)²`, n: 'KNN n\'a pas de phase d\'entraînement : il mémorise les points et compare des distances.' },
      idea: [['🗄️', 'Données', '(x₁, x₂, classe)'], ['📏', 'Distances', 'k voisins'], ['🗳️', 'Prédiction', 'vote → ŷ']] },
    tree: { but: 'Classer un point avec une suite de questions simples, choisies pour séparer au mieux les classes.',
      eq: '{x}<sub>j</sub> ≤ {s} ? → oui / non',
      vars: [['x', 'Variable testée (x₁ ou x₂)'], ['s', "Seuil choisi par l'arbre"], ['Gini', 'Impureté du nœud (0 = une seule classe)'], ['p', 'Proportion de la classe k dans le nœud']],
      cost: { t: 'Le critère de découpe (Gini)', f: `{Gini} = 1 − ${SUM('', 'k')}{p}<sub>k</sub>²`, n: 'À chaque nœud, l\'arbre choisit la question qui rend les deux groupes les plus <b>purs</b>.' },
      idea: [['🗄️', 'Données', '(x₁, x₂, classe)'], ['🌳', 'Apprentissage', 'questions'], ['🍃', 'Prédiction', 'classe de la feuille']] },
    svm: { but: 'Séparer deux classes avec la frontière la plus éloignée des points : la plus grande marge.',
      eq: '{w}·{x} + {b} = 0',
      vars: [['w', 'Orientation de la frontière'], ['x', 'Point (x₁, x₂)'], ['b', 'Décalage de la frontière'], ['C', 'Pénalité des points mal placés'], ['ξ', 'Erreur d\'un point dans la marge']],
      cost: { t: 'La fonction à minimiser', f: `${FR(1, 2)}‖{w}‖² + {C}·${SUM('', 'i')}{ξ}<sub>i</sub>`, n: 'Petit ‖w‖ = grande marge (2/‖w‖), tout en limitant les erreurs ξ<sub>i</sub>.' },
      idea: [['🗄️', 'Données', 'classes ±1'], ['📐', 'Apprentissage', 'marge maximale'], ['🎯', 'Prédiction', 'signe(w·x + b)']] },
    nn: { but: "Apprendre une frontière complexe en corrigeant les poids du réseau à partir de son erreur.",
      eq: '{ŷ} = σ({v}·{f}({W}·{x} + {b}) + {b})',
      vars: [['x', 'Entrées x₁, x₂'], ['W', 'Poids entrée → couche cachée'], ['f', 'Activation (tanh, ReLU…)'], ['v', 'Poids couche cachée → sortie'], ['b', 'Biais'], ['ŷ', 'Probabilité de la classe 1'], ['η', "Taux d'apprentissage"], ['L', 'Perte (entropie croisée)']],
      cost: { t: 'La perte (entropie croisée)', f: `{L} = −[ y·log {ŷ} + (1 − y)·log(1 − {ŷ}) ]`, n: 'La rétropropagation calcule ∂L/∂poids, puis : poids ← poids − η·∂L/∂poids.' },
      idea: [['🗄️', 'Données', '(x₁, x₂, y)'], ['🧠', 'Apprentissage', 'rétropropagation'], ['🎯', 'Prédiction', 'ŷ ≥ 0,5 ?']] },
    compare: { but: 'Trouver le classifieur qui classe le mieux des points qu\'il n\'a jamais vus.',
      eq: 'meilleur = max {précision}<sub>test</sub>',
      vars: [['précision', 'Part des points de test bien classés']], models: ['Régression logistique', 'KNN', 'Arbre de décision', 'SVM (RBF)', 'Réseau de neurones'],
      cost: { t: 'Le critère : précision', f: `{précision} = ${FR('bien classés', 'total')}`, n: 'Mêmes données pour les 5 classifieurs : la comparaison est équitable.' },
      idea: [['🗄️', 'Mêmes données', 'train / test'], ['⚙️', '5 modèles', 'entraînés'], ['🏆', 'Classement', 'précision']] },
    kmeans: { but: 'Regrouper des points sans étiquette en k groupes compacts.',
      eq: 'groupe(x) = argmin<sub>k</sub> ‖{x} − {μ}<sub>k</sub>‖',
      vars: [['x', 'Un point (sans étiquette)'], ['μ', "Centre (moyenne) d'un groupe"], ['k', 'Nombre de groupes'], ['J', 'Inertie : dispersion des groupes']],
      cost: { t: "L'inertie (à minimiser)", f: `{J} = ${SUM('k', '')}${SUM('', 'x∈C<sub>k</sub>')}‖{x} − {μ}<sub>k</sub>‖²`, n: 'On alterne : affecter chaque point au centre le plus proche, puis recalculer chaque centre.' },
      idea: [['🗄️', 'Données', 'sans étiquette'], ['🔁', 'Apprentissage', 'centres μ'], ['🧩', 'Résultat', 'k groupes']] },
    hier: { but: 'Construire une hiérarchie de groupes en fusionnant pas à pas les groupes les plus proches.',
      eq: 'fusionner {A} et {B} si {d}(A, B) est minimale',
      vars: [['A', 'Premier groupe'], ['B', 'Second groupe'], ['d', 'Distance entre deux groupes'], ['k', 'Nombre de groupes final']],
      cost: { t: 'La distance entre groupes', f: `{d}({A}, {B}) = min ‖a − b‖`, n: '<b>Lien simple</b> : la distance entre les deux points les plus proches des deux groupes.' },
      idea: [['🗄️', 'Données', 'sans étiquette'], ['🔗', 'Fusions', 'dendrogramme'], ['✂️', 'Résultat', 'coupe → k groupes']] },
    dbscan: { but: 'Trouver des groupes denses de forme quelconque et repérer les points isolés (le bruit).',
      eq: 'x cœur ⇔ |{N}<sub>ε</sub>(x)| ≥ {minPts}',
      vars: [['N', 'Voisinage du point x'], ['ε', 'Rayon du voisinage'], ['minPts', 'Voisins minimum pour être un cœur']],
      cost: { t: 'Le voisinage', f: `{N}<sub>{ε}</sub>(x) = &#123; y : d(x, y) ≤ {ε} &#125;`, n: 'Les groupes se propagent de cœur en cœur ; les points isolés deviennent du <b>bruit</b>.' },
      idea: [['🗄️', 'Données', 'sans étiquette'], ['📡', 'Voisinages', 'ε, minPts'], ['🧩', 'Résultat', 'groupes + bruit']] },
    cmpUns: { but: 'Voir quel algorithme de clustering retrouve le mieux les vrais groupes, selon la forme des données.',
      eq: 'meilleur = max {ARI}',
      vars: [['ARI', 'Ressemblance avec les vrais groupes (indice de Rand ajusté)']], models: ['K-means', 'Clustering hiérarchique', 'DBSCAN'],
      cost: { t: 'Le critère : ARI', f: `{ARI} ∈ [−1 ; 1]`, n: '1 (100 %) = groupes identiques aux vrais groupes ; 0 = pas mieux que le hasard.' },
      idea: [['🗄️', '3 formes', 'ronds, lunes, cercles'], ['⚙️', '3 algorithmes', 'appliqués'], ['🏆', 'Bilan', 'ARI']] },
    qlearn: { but: "Apprendre à un agent le meilleur chemin jusqu'à l'arrivée, uniquement grâce aux récompenses.",
      eq: '{Q}(s,a) ← {Q}(s,a) + {α}·[cible − {Q}(s,a)]',
      vars: [['Q', "Valeur de l'action a dans la case s"], ['α', "Taux d'apprentissage"], ['r', 'Récompense reçue'], ['γ', 'Importance du futur'], ['ε', "Part d'exploration (actions au hasard)"]],
      cost: { t: 'La cible (équation de Bellman)', f: `cible = {r} + {γ}·max<sub>a′</sub> {Q}(s′, a′)`, n: "L'agent rapproche Q(s,a) de la récompense obtenue plus la meilleure valeur future." },
      idea: [['🗺️', 'Environnement', 'labyrinthe'], ['🔁', 'Apprentissage', 'table Q'], ['🏆', 'Politique', 'meilleur chemin']] },
  };
  for (const id in I) if (FICHES[id]) FICHES[id].intro = I[id];
})();
