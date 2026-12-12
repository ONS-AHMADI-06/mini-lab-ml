<div align="center">

# 🧪 Mini Lab ML

### Un laboratoire animé pour **voir apprendre** les algorithmes de Machine Learning

[![Démo en ligne](https://img.shields.io/badge/D%C3%A9mo-en%20ligne-7c3aed?style=for-the-badge&logo=githubpages&logoColor=white)](https://ONS-AHMADI-06.github.io/mini-lab-ml/)
![HTML5](https://img.shields.io/badge/HTML5-E34F26?style=for-the-badge&logo=html5&logoColor=white)
![CSS3](https://img.shields.io/badge/CSS3-1572B6?style=for-the-badge&logo=css3&logoColor=white)
![JavaScript](https://img.shields.io/badge/JavaScript-F7DF1E?style=for-the-badge&logo=javascript&logoColor=black)
![Licence MIT](https://img.shields.io/badge/Licence-MIT-16a34a?style=for-the-badge)

<img src="docs/captures/01-page-de-garde.jpg" alt="Page de garde du Mini Lab ML" width="85%">

</div>

---

## 🎯 Objectif

**Maîtriser en profondeur le concept de Machine Learning**, en passant de la **compréhension théorique** à la **mise en pratique** et à l'**interprétation des résultats**.

La consigne du TP était d'étudier *un* algorithme. Ce projet va plus loin : il réunit **12 algorithmes** dans un même laboratoire, les anime **étape par étape** et les **compare sur les mêmes données**, pour répondre à la vraie question : *quel algorithme choisir face à un problème ?*

> 💡 Il n'existe pas de *meilleur* algorithme… il existe le **bon algorithme** pour le **bon problème**.

---

## ✨ Fonctionnalités

| | Fonctionnalité | Description |
|---|---|---|
| 🎬 | **Animation pas à pas** | Chaque algorithme est découpé en grandes étapes ; l'animation joue une étape puis **s'arrête**, pour laisser le temps d'expliquer |
| 🧮 | **Page d'équation** | Avant chaque animation : l'équation, le rôle de chaque variable, l'objectif, la fonction de coût et l'idée clé |
| 🎛️ | **Paramètres interactifs** | Nombre de points, taux d'apprentissage, *k*, profondeur, *ε*… : chaque réglage relance la démonstration |
| 🐍 | **Code Python** | Pour chaque algorithme, le code équivalent avec **scikit-learn** |
| 📊 | **Résultats** | Indicateurs (MSE, R², précision, inertie, ARI…) et calcul de l'étape en cours |
| ⚖️ | **Comparaisons** | Une comparaison par famille, sur **exactement les mêmes données** |
| 🖥️ | **Mode présentation** | Navigation complète au clavier, plein écran, aucune installation |

---

## 🧠 Algorithmes couverts

| Famille | Algorithmes |
|---|---|
| 📈 **Supervisé · Régression** | Régression linéaire univariée · multivariée · polynomiale · régularisée (Ridge / Lasso) · *comparaison* |
| 🏷️ **Supervisé · Classification** | KNN · Arbre de décision · SVM · Réseau de neurones · *comparaison* |
| 🧩 **Non supervisé · Clustering** | K-means · Clustering hiérarchique · DBSCAN · *comparaison* |
| 🏆 **Renforcement** | Q-learning |

---

## 📸 Aperçu

<table>
  <tr>
    <td width="50%"><img src="docs/captures/02-objectif.jpg" alt="Objectif du projet"><p align="center"><b>Objectif du projet</b></p></td>
    <td width="50%"><img src="docs/captures/03-systeme-expert.jpg" alt="Du système expert au Machine Learning"><p align="center"><b>Du système expert au Machine Learning</b></p></td>
  </tr>
  <tr>
    <td><img src="docs/captures/04-parcours.jpg" alt="Le parcours des algorithmes"><p align="center"><b>Le parcours des algorithmes</b></p></td>
    <td><img src="docs/captures/05-equation.jpg" alt="Page d'équation"><p align="center"><b>Page d'équation de chaque algorithme</b></p></td>
  </tr>
  <tr>
    <td><img src="docs/captures/06-animation-regression.jpg" alt="Animation de la régression linéaire"><p align="center"><b>Régression linéaire : prédiction</b></p></td>
    <td><img src="docs/captures/07-reseau-de-neurones.jpg" alt="Réseau de neurones"><p align="center"><b>Réseau de neurones : rétropropagation</b></p></td>
  </tr>
  <tr>
    <td><img src="docs/captures/08-q-learning.jpg" alt="Q-learning"><p align="center"><b>Q-learning : politique apprise</b></p></td>
    <td><img src="docs/captures/09-conclusion.jpg" alt="Conclusion"><p align="center"><b>Conclusion</b></p></td>
  </tr>
</table>

---

## 🚀 Lancer le projet

Aucune installation, aucun serveur, aucune connexion Internet nécessaire.

**En ligne :** 👉 [https://ONS-AHMADI-06.github.io/mini-lab-ml/](https://ONS-AHMADI-06.github.io/mini-lab-ml/)

**En local :**

```bash
git clone https://github.com/ONS-AHMADI-06/mini-lab-ml.git
cd mini-lab-ml
```

Puis ouvrir `index.html` dans Chrome, Edge ou Firefox (appuyer sur **F11** pour le plein écran).

---

## ⌨️ Navigation

| Touche | Action |
|---|---|
| `→` / `Entrée` | Étape suivante (l'animation joue une étape puis s'arrête) |
| `←` | Étape précédente |
| `Espace` | Pause / rejouer l'étape |
| `N` / `P` | Algorithme suivant / précédent |
| `F` | Plein écran |
| `Échap` | Retour au parcours |

**Déroulé de la présentation :** page de garde → objectif du projet → du système expert au ML → qu'est-ce que le ML ? → trois façons d'apprendre → parcours → 15 démonstrations → conclusion → merci.

---

## 🗂️ Structure du projet

```text
mini-lab-ml/
├── index.html                  # Point d'entrée : structure des pages
├── css/
│   └── style.css               # Toute la mise en forme (présentation + démonstrations)
├── js/
│   ├── engine.js               # Moteur : dessin Canvas, lecture étape par étape, navigation
│   ├── pages.js                # Pages d'introduction, conclusion et remerciements
│   ├── fam.js                  # Page « Trois façons d'apprendre »
│   └── algorithmes/
│       ├── regression.js       # Régressions univariée, multivariée, polynomiale, Ridge/Lasso
│       ├── classification.js   # KNN, arbre de décision, SVM
│       ├── reseau-neurones.js  # Réseau de neurones (propagation, rétropropagation)
│       ├── clustering.js       # K-means, clustering hiérarchique, DBSCAN
│       ├── renforcement.js     # Q-learning
│       ├── comparaison.js      # Comparaison des classifieurs
│       └── fiches.js           # Équations, variables, objectifs, code Python
├── assets/
│   ├── images/                 # Illustrations des pages de présentation
│   └── fonts/                  # Polices embarquées (fonctionne hors ligne)
├── docs/captures/              # Captures d'écran du README
├── README.md
└── LICENSE
```

---

## 🛠️ Technologies

- **HTML5 / CSS3** : interface, mise en page responsive, animations
- **JavaScript (vanilla)** : implémentation de chaque algorithme *from scratch* (descente de gradient, CART/Gini, SVM, rétropropagation, K-means, DBSCAN, Q-learning…)
- **Canvas 2D** : dessin des données, des frontières de décision et des animations
- **Python / scikit-learn** : code de référence affiché pour chaque algorithme

---

## 🎓 Contexte

Projet réalisé dans le cadre de l'**examen de TP de Machine Learning**
**Licence 3 — Génie Logiciel et Systèmes d'Information (LSI3)**
**Faculté des Sciences et Techniques de Sidi Bouzid** — Année universitaire 2026-2027
Encadrante : **Mme Karima Garaoui**

---

## 👩‍💻 Auteure

**Ons Ahmadi** — Étudiante en Licence 3 Sciences Informatiques (GL & SI)

[![GitHub](https://img.shields.io/badge/GitHub-VOTRE--PSEUDO-181717?style=flat-square&logo=github)](https://github.com/ONS-AHMADI-06)

---

<div align="center">

Distribué sous licence **MIT** — voir [LICENSE](LICENSE).

⭐ Si ce projet vous a aidé à comprendre le Machine Learning, n'hésitez pas à lui donner une étoile !

</div>
