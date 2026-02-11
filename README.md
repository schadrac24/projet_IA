# 🔍 Détection de Fraude par Carte Bancaire

Pipeline complet de préparation de données pour la détection automatique de transactions frauduleuses par apprentissage automatique.

---

## 📋 Description

Ce projet met en œuvre un pipeline end-to-end de préparation de données pour détecter les fraudes bancaires dans un contexte de déséquilibre extrême des classes (0,17% de fraudes). Le système traite plus de 284 000 transactions et applique des techniques avancées de feature engineering et de rééquilibrage pour préparer un jeu de données optimisé pour l'entraînement de modèles de classification.

## 🎯 Objectif / Contexte

### Problématique
Les institutions financières doivent identifier les transactions frauduleuses parmi des millions de transactions légitimes, en temps réel. Le défi principal est le **déséquilibre massif** des données : seulement 492 fraudes sur 284 807 transactions (0,17%).

### Pourquoi c'est intéressant ?
- **Impact réel** : La fraude bancaire coûte des milliards d'euros aux institutions financières chaque année
- **Défi technique** : Apprentissage sur données extrêmement déséquilibrées
- **Classification binaire** : Problème supervisé avec deux classes (légitime/frauduleuse)
- **Confidentialité** : Travail sur données réelles anonymisées par PCA (Analyse en Composantes Principales)

## 📊 Données

### Source
- **Dataset** : [Credit Card Fraud Detection (Kaggle)](https://www.kaggle.com/mlg-ulb/creditcardfraud)
- **Origine** : Transactions réelles de clients européens (septembre 2013)

### Caractéristiques
- **Taille** : 284 807 transactions
- **Variables** : 31 colonnes
  - `Time` : Temps écoulé depuis la première transaction (en secondes)
  - `Amount` : Montant de la transaction
  - `V1` à `V28` : Variables anonymisées issues d'une transformation PCA (confidentialité)
  - `Class` : Variable cible (0 = légitime, 1 = fraude)

### Déséquilibre
- **Classe 0 (légitime)** : 284 315 transactions (99,83%)
- **Classe 1 (fraude)** : 492 transactions (0,17%)

## 🔬 Méthodologie / Analyse

### 1. Exploration et Diagnostic des Données
- Chargement et compréhension de la structure du dataset
- Analyse statistique descriptive (distribution, asymétrie, outliers)
- Détection des valeurs manquantes et vérification de l'intégrité des données
- Visualisation de la distribution des classes et identification du déséquilibre

### 2. Nettoyage des Données
- Vérification de l'absence de valeurs manquantes
- Validation des types de données
- Contrôle de la cohérence des variables

### 3. Feature Engineering
- **Transformation logarithmique** de `Amount` : réduction du skewness de ~16.98 à ~0.16
- **Extraction temporelle** : conversion de `Time` en heure cyclique (0-23h)
- **Standardisation** : mise à l'échelle de `Amount_Log` et `Heure` pour cohérence avec V1-V28
- **Target Encoding** : encodage de l'heure par son taux de fraude moyen
- **Z-score contextualisé** : détection d'anomalies de montant selon la période horaire

### 4. Rééquilibrage des Classes
Comparaison de 4 méthodes pour résoudre le déséquilibre :

| Méthode | Principe | Résultat |
|---------|----------|----------|
| **Random Oversampling** | Duplication de la classe minoritaire | Équilibrage 50/50 |
| **SMOTE** | Génération synthétique par k-NN | Équilibrage 50/50 + diversité |
| **Random Undersampling** | Suppression aléatoire de la classe majoritaire | Réduction du dataset |
| **Tomek Links** | Suppression des paires ambiguës | Nettoyage ciblé |

**Méthode retenue** : SMOTE (Synthetic Minority Over-sampling Technique)

### 5. Validation du Dataset Final
- Dimensions finales : **454 902 observations × 32 variables**
- Équilibre parfait : **50% classe 0, 50% classe 1**
- Aucune valeur manquante
- Prêt pour l'entraînement d'un modèle de Machine Learning

## 🎯 Résultats Clés

### 1. Déséquilibre Initial Quantifié
Le dataset présente un déséquilibre extrême de **1:578** (1 fraude pour 578 transactions légitimes), rendant impossible l'entraînement direct d'un modèle performant.

### 2. Feature Engineering Efficace
- Réduction du skewness de `Amount` de **16.98 → 0.16** grâce à la transformation logarithmique
- Création de 4 nouvelles features exploitant les patterns temporels et les anomalies de montant
- Toutes les variables sont désormais sur une échelle comparable (standardisation)

### 3. Rééquilibrage Optimal avec SMOTE
Le dataset final contient **227 451 observations de chaque classe** (454 902 au total), permettant un apprentissage équilibré sans perte d'information grâce à la génération synthétique.

### 4. Pipeline Reproductible et Structuré
Chaque étape est documentée et justifiée : exploration → nettoyage → transformation → feature engineering → rééquilibrage → validation.

### 5. Prêt pour la Production
Le dataset final est propre, équilibré, enrichi et validé, réduisant considérablement le temps de développement du modèle de classification.

### 📈 Visualisation : Distribution des Classes

```
Dataset Original                    Dataset Final (SMOTE)
┌─────────────────────┐            ┌─────────────────────┐
│ Classe 0: 99.83%    │            │ Classe 0: 50.00%    │
│ █████████████████   │            │ ██████████          │
│                     │            │                     │
│ Classe 1: 0.17%     │    ──►     │ Classe 1: 50.00%    │
│ ▏                   │            │ ██████████          │
└─────────────────────┘            └─────────────────────┘
```

**Impact** : Le rééquilibrage permet au modèle d'apprendre efficacement les patterns de fraude sans être biaisé vers la classe majoritaire.

## 🛠️ Technologies Utilisées

- **Langage** : Python 3.13
- **Manipulation de données** : pandas, NumPy
- **Visualisation** : matplotlib, seaborn
- **Analyses statistiques** : scipy.stats
- **Rééquilibrage** : imbalanced-learn (SMOTE, Tomek Links)
- **Machine Learning** : scikit-learn (preprocessing, train_test_split)
- **Environnement** : Jupyter Notebook

### Bibliothèques principales
```python
pandas==2.x
numpy==1.x
matplotlib==3.x
seaborn==0.13.x
scipy==1.x
scikit-learn==1.x
imbalanced-learn==0.x
```

## 📁 Structure du Projet

```
📦 fraud-detection-pipeline
├── 📓 Projet_ia1__2__1.ipynb    # Notebook principal avec tout le pipeline
├── 📄 README.md                  # Documentation du projet
├── 📊 creditcard.csv             # Dataset (à télécharger depuis Kaggle)
└── 📈 visualisations/            # Graphiques générés (optionnel)
```

## 🚀 Installation et Utilisation

### Prérequis
```bash
pip install pandas numpy matplotlib seaborn scipy scikit-learn imbalanced-learn
```

### Exécution
1. Télécharger le dataset depuis [Kaggle](https://www.kaggle.com/mlg-ulb/creditcardfraud)
2. Placer `creditcard.csv` dans le même dossier que le notebook
3. Ouvrir `Projet_ia1__2__1.ipynb` avec Jupyter Notebook
4. Exécuter les cellules séquentiellement

### Temps d'exécution
- Exploration et nettoyage : ~2-3 minutes
- Feature engineering : ~1-2 minutes
- Rééquilibrage SMOTE : ~3-5 minutes
- **Total** : ~10 minutes sur un ordinateur standard

## 📚 Concepts Clés Utilisés

- **PCA (Principal Component Analysis)** : Anonymisation des données sensibles
- **Skewness & Log Transformation** : Normalisation des distributions asymétriques
- **Target Encoding** : Encodage supervisé basé sur la variable cible
- **Z-Score** : Détection d'anomalies standardisée
- **SMOTE** : Sur-échantillonnage synthétique intelligent
- **Tomek Links** : Nettoyage de la frontière de décision
- **Class Imbalance** : Gestion du déséquilibre des classes

## 🎓 Apprentissages et Insights

### Points forts du projet
✅ Pipeline complet et professionnel de préparation de données  
✅ Gestion rigoureuse d'un déséquilibre extrême (0,17% de fraudes)  
✅ Feature engineering créatif exploitant Time et Amount  
✅ Comparaison objective de 4 méthodes de rééquilibrage  
✅ Documentation détaillée et reproductible  

### Améliorations futures
- Entraînement de modèles (Random Forest, XGBoost, Neural Networks)
- Validation croisée stratifiée
- Optimisation des hyperparamètres
- Analyse des features les plus discriminantes
- Déploiement du modèle en production (API REST)

## Yves Allou Guichard



- 📧 Email : allouyvrdguichard@gmail.com]
- 💼 LinkedIn :https://www.linkedin.com/feed/
- 🐙 GitHub : [github.com/votre-username](https://github.com/shadrac24)


---

## 📄 Licence

Ce projet est un travail académique réalisé dans le cadre d'un cours d'intelligence artificielle et de machine learning.

## 🙏 Remerciements

- Dataset fourni par [Machine Learning Group - ULB](https://www.kaggle.com/mlg-ulb/creditcardfraud)
- Inspiration : cours de préparation de données et de machine learning
- Communauté Kaggle pour les discussions et best practices

---

⭐ **Si ce projet vous a été utile, n'hésitez pas à lui donner une étoile !**
