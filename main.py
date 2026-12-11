"""
FinTech Customer Churn Prediction - Machine Learning
====================================================

Projenin amacı
--------------
Dijital ödeme / elektronik cüzdan hizmeti sunan bir FinTech şirketinin
müşterilerinin hizmeti terk etme (churn) olasılığını, müşteri davranışı ve
finansal hizmet kullanım alışkanlıklarından yola çıkarak tahmin eden bir
ikili sınıflandırma sistemi geliştirmek.

    churn = 0 -> Müşteri hizmeti kullanmaya devam ediyor.
    churn = 1 -> Müşteri hizmeti terk ediyor.

ÖNEMLİ: Kullanılan veri seti NumPy ve Pandas ile üretilmiş SENTETİK bir veri
setidir. Gerçek müşteri verisi DEĞİLDİR ve hiçbir gerçek kişi, kurum veya
finansal işlemi temsil etmez. Proje eğitim amaçlıdır.

Kullanılan kütüphaneler
-----------------------
- numpy, pandas        : Sentetik veri üretimi ve veri işleme
- scikit-learn         : Pipeline, ColumnTransformer, SimpleImputer,
                         OneHotEncoder, StandardScaler, train_test_split,
                         LogisticRegression, KNeighborsClassifier,
                         DecisionTreeClassifier ve değerlendirme metrikleri
- matplotlib, seaborn  : Görselleştirme

Çalıştırma adımları
-------------------
1. Sanal ortam oluşturun:      python -m venv .venv
2. Ortamı etkinleştirin:       source .venv/bin/activate   (Windows: .venv\\Scripts\\activate)
3. Bağımlılıkları kurun:       pip install -r requirements.txt
4. Projeyi çalıştırın:         python main.py

Çalıştırma sonunda:
- data/fintech_customers.csv yoksa otomatik üretilir (varsa okunur).
- outputs/ klasörüne 5 grafik kaydedilir.
- Konsola veri analizi, validation karşılaştırması, test sonuçları ve
  sonuçlara dayalı yorum yazdırılır.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.colors import LinearSegmentedColormap
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

# ---------------------------------------------------------------------------
# Sabitler
# ---------------------------------------------------------------------------
RANDOM_STATE = 42
N_CUSTOMERS = 5000

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "fintech_customers.csv"
OUTPUT_DIR = BASE_DIR / "outputs"

TARGET = "churn"
ID_COLUMN = "customer_id"

# Ham verideki sayısal kolonlar (geçerlilik kontrolü için)
RAW_NUMERIC_COLUMNS = [
    "age",
    "monthly_income",
    "subscription_months",
    "monthly_transaction_count",
    "average_transaction_amount",
    "monthly_transaction_volume",
    "failed_transaction_count",
    "support_ticket_count",
    "days_since_last_transaction",
    "digital_wallet_balance",
]

# Modelde kullanılacak öznitelik grupları
CONTINUOUS_FEATURES = [
    "age",
    "monthly_income",
    "customer_tenure_years",
    "monthly_transaction_count",
    "average_transaction_amount",
    "monthly_transaction_volume",
    "failed_transaction_count",
    "support_ticket_count",
    "days_since_last_transaction",
    "digital_wallet_balance",
    "failed_transaction_ratio",
]
BINARY_FEATURES = ["support_ticket_exists", "customer_inactivity_flag"]
CATEGORICAL_FEATURES = ["city", "membership_type", "income_group"]

# Grafik renkleri (renk körlüğü açısından doğrulanmış kategorik sıra)
COLOR_BLUE = "#257de0"
COLOR_ORANGE = "#f47230"
COLOR_AQUA = "#00b894"
COLOR_TEXT = "#191919"
COLOR_MUTED = "#666666"
COLOR_GRID = "#e5e5e5"
MODEL_COLORS = {
    "Logistic Regression": COLOR_BLUE,
    "K-Nearest Neighbors": COLOR_ORANGE,
    "Decision Tree": COLOR_AQUA,
}


# ---------------------------------------------------------------------------
# 1. Sentetik veri üretimi
# ---------------------------------------------------------------------------
def generate_synthetic_data(n_customers=N_CUSTOMERS, seed=RANDOM_STATE):
    """Mantıklı davranış ilişkileri içeren sentetik FinTech müşteri verisi üretir.

    Churn, bir lojistik risk skorundan Bernoulli örneklemesiyle üretilir;
    yani hedef deterministik değildir ve gerçek hayattaki belirsizliği taşır.
    """
    rng = np.random.default_rng(seed)

    age = np.clip(rng.normal(38, 11, n_customers), 18, 75).round().astype(int)

    # Gelir: sağa çarpık (lognormal) ve yaşla hafif artan
    income = rng.lognormal(mean=10.2, sigma=0.45, size=n_customers)
    income *= 1 + (age - 38) * 0.008
    monthly_income = np.clip(income, 17_000, 250_000).round(-2)

    cities = ["Istanbul", "Ankara", "Izmir", "Bursa", "Antalya", "Adana", "Other"]
    city_probs = [0.32, 0.15, 0.12, 0.08, 0.07, 0.06, 0.20]
    city = rng.choice(cities, size=n_customers, p=city_probs)

    subscription_months = rng.integers(1, 121, size=n_customers)

    # Üyelik tipi gelir ile ilişkili: yüksek gelir -> üst segment olasılığı artar
    income_z = (np.log(monthly_income) - np.log(monthly_income).mean()) / np.log(
        monthly_income
    ).std()
    membership_score = income_z + rng.normal(0, 1, n_customers)
    membership_type = np.select(
        [membership_score < -0.4, membership_score < 0.6, membership_score < 1.4],
        ["Basic", "Silver", "Gold"],
        default="Premium",
    )
    membership_level = pd.Series(membership_type).map(
        {"Basic": 0, "Silver": 1, "Gold": 2, "Premium": 3}
    ).to_numpy()

    # İşlem sayısı: üst segment ve genç müşteriler daha aktif
    activity_rate = np.exp(
        2.6 + 0.18 * membership_level - 0.008 * (age - 38) + rng.normal(0, 0.35, n_customers)
    )
    monthly_transaction_count = rng.poisson(activity_rate)

    average_transaction_amount = (
        monthly_income * 0.012 * rng.lognormal(0, 0.4, n_customers)
    ).round(2)
    monthly_transaction_volume = (
        monthly_transaction_count * average_transaction_amount
    ).round(2)

    # Başarısız işlemler: müşteri bazında değişen bir hata oranı
    failure_rate = rng.beta(1.5, 25, n_customers)
    failed_transaction_count = rng.binomial(monthly_transaction_count, failure_rate)

    # Destek talepleri başarısız işlemlerle birlikte artar
    support_ticket_count = rng.poisson(0.3 + 0.35 * failed_transaction_count)

    # Son işlemden bu yana geçen gün: az işlem yapan müşterilerde daha uzun
    days_since_last_transaction = np.clip(
        rng.exponential(30 / np.sqrt(monthly_transaction_count + 1) * 3),
        0,
        180,
    ).round().astype(int)

    digital_wallet_balance = (
        monthly_income * rng.uniform(0.01, 0.25, n_customers)
    ).round(2)

    # --- Churn risk skoru (gizli, modelde kullanılmaz) ---
    failed_ratio = failed_transaction_count / np.maximum(monthly_transaction_count, 1)
    risk_logit = (
        -1.7
        + 9.0 * failed_ratio
        + 0.40 * support_ticket_count
        + 0.035 * days_since_last_transaction
        - 0.015 * subscription_months
        - 0.30 * membership_level
        - 0.03 * monthly_transaction_count
        - 0.0000025 * digital_wallet_balance
        + 0.01 * np.abs(age - 40)
        + rng.normal(0, 0.8, n_customers)  # gözlemlenmeyen faktörler / gürültü
    )
    churn_probability = 1 / (1 + np.exp(-risk_logit))
    churn = rng.binomial(1, churn_probability)

    df = pd.DataFrame(
        {
            "customer_id": [f"CUST{idx:05d}" for idx in range(1, n_customers + 1)],
            "age": age,
            "monthly_income": monthly_income,
            "city": city,
            "subscription_months": subscription_months,
            "membership_type": membership_type,
            "monthly_transaction_count": monthly_transaction_count,
            "average_transaction_amount": average_transaction_amount,
            "monthly_transaction_volume": monthly_transaction_volume,
            "failed_transaction_count": failed_transaction_count,
            "support_ticket_count": support_ticket_count,
            "days_since_last_transaction": days_since_last_transaction,
            "digital_wallet_balance": digital_wallet_balance,
            "churn": churn,
        }
    )

    # Gerçek hayattaki eksik kayıtları taklit etmek için rastgele eksik değerler
    missing_plan = {
        "monthly_income": 0.04,
        "city": 0.02,
        "average_transaction_amount": 0.03,
        "days_since_last_transaction": 0.03,
        "digital_wallet_balance": 0.05,
    }
    for column, ratio in missing_plan.items():
        mask = rng.random(n_customers) < ratio
        df.loc[mask, column] = np.nan

    return df


def load_or_create_dataset(path=DATA_PATH):
    """CSV varsa okur, yoksa sentetik veriyi üretip CSV olarak kaydeder."""
    if path.exists():
        print(f"[Bilgi] Veri seti okunuyor: {path.relative_to(BASE_DIR)}")
        return pd.read_csv(path)

    print("[Bilgi] Veri seti bulunamadı, sentetik veri üretiliyor...")
    path.parent.mkdir(parents=True, exist_ok=True)
    df = generate_synthetic_data()
    df.to_csv(path, index=False)
    print(f"[Bilgi] Sentetik veri kaydedildi: {path.relative_to(BASE_DIR)}")
    return df


# ---------------------------------------------------------------------------
# 2. Keşifsel veri analizi
# ---------------------------------------------------------------------------
def explore_dataset(df):
    """İlk satırlar, boyut, veri tipleri, eksik değerler ve hedef dağılımı."""
    print_section("KEŞİFSEL VERİ ANALİZİ")
    print("Not: Bu veri seti SENTETİKTİR, gerçek müşteri verisi değildir.\n")

    with pd.option_context("display.max_columns", None, "display.width", 200):
        print("İlk 5 satır:")
        print(df.head(), "\n")

    print(f"Veri seti boyutu: {df.shape[0]} satır x {df.shape[1]} sütun\n")
    print("Veri tipleri:")
    print(df.dtypes.to_string(), "\n")

    missing = df.isna().sum()
    missing = missing[missing > 0]
    print("Eksik değerler (sütun bazında):")
    if missing.empty:
        print("Eksik değer yok.\n")
    else:
        missing_report = pd.DataFrame(
            {"eksik_sayi": missing, "eksik_oran_%": (missing / len(df) * 100).round(2)}
        )
        print(missing_report.to_string(), "\n")

    counts = df[TARGET].value_counts().sort_index()
    ratios = df[TARGET].value_counts(normalize=True).sort_index() * 100
    print("Hedef değişken (churn) dağılımı:")
    for label in counts.index:
        print(f"  churn={label}: {counts[label]} müşteri (%{ratios[label]:.2f})")

    print("\nSayısal değişkenlerin churn ile korelasyonu:")
    correlations = (
        df[RAW_NUMERIC_COLUMNS + [TARGET]].corr()[TARGET].drop(TARGET).sort_values()
    )
    print(correlations.round(3).to_string())


# ---------------------------------------------------------------------------
# 3. Veri temizleme ve öznitelik mühendisliği
# ---------------------------------------------------------------------------
def clean_invalid_values(df):
    """Geçersiz değerleri NaN'a çevirir; doldurma işlemi pipeline içinde yapılır.

    Doldurmayı burada değil pipeline içinde yapmak, medyan / mod gibi
    istatistiklerin yalnızca eğitim verisinden öğrenilmesini sağlar.
    """
    df = df.copy()
    df = df.drop_duplicates(subset=ID_COLUMN)

    # Negatif tutar, sayı veya süre finansal açıdan geçersizdir
    for column in RAW_NUMERIC_COLUMNS:
        invalid = df[column] < 0
        if invalid.any():
            print(f"[Uyarı] {column}: {invalid.sum()} negatif değer NaN yapıldı.")
            df.loc[invalid, column] = np.nan

    invalid_age = ~df["age"].between(18, 100) & df["age"].notna()
    if invalid_age.any():
        print(f"[Uyarı] age: {invalid_age.sum()} geçersiz yaş NaN yapıldı.")
        df.loc[invalid_age, "age"] = np.nan

    # Başarısız işlem sayısı toplam işlem sayısını aşamaz
    impossible = df["failed_transaction_count"] > df["monthly_transaction_count"]
    if impossible.any():
        print(f"[Uyarı] {impossible.sum()} kayıtta başarısız işlem > toplam işlem.")
        df.loc[impossible, "failed_transaction_count"] = np.nan

    return df


def engineer_features(df):
    """FinTech davranışlarını temsil eden yeni öznitelikler üretir.

    Tüm dönüşümler satır bazlıdır ve sabit eşikler kullanır; veri setinden
    istatistik öğrenmediği için split öncesinde uygulanması sızıntı yaratmaz.
    """
    df = df.copy()

    # failed_transaction_ratio: işlem deneyiminin kalitesi. Ham sayı aktif
    # müşteride doğal olarak yüksektir; oran ise deneyimi normalize eder.
    # İşlem sayısı 0 ise sıfıra bölmeyi önlemek için oran 0 kabul edilir.
    transactions = df["monthly_transaction_count"]
    df["failed_transaction_ratio"] = np.where(
        transactions > 0,
        df["failed_transaction_count"] / transactions.where(transactions > 0),
        0.0,
    )
    df.loc[df["failed_transaction_count"].isna(), "failed_transaction_ratio"] = np.nan

    # support_ticket_exists: destek talebi açmak, müşterinin bir sorun
    # yaşadığının en güçlü sinyallerinden biridir.
    df["support_ticket_exists"] = (df["support_ticket_count"] > 0).astype(float)
    df.loc[df["support_ticket_count"].isna(), "support_ticket_exists"] = np.nan

    # customer_tenure_years: sadakat süresinin yorumlanabilir ölçeği.
    # subscription_months ile birebir doğrusal ilişkili olduğundan modelde
    # yalnızca bu kolon kullanılır (çoklu doğrusal bağlantıyı önler).
    df["customer_tenure_years"] = (df["subscription_months"] / 12).round(2)

    # income_group: gelir segmenti; ürün ve fiyatlama stratejisinde kullanılır.
    # Sabit eşikler kullanılır (quantile tüm veriden hesaplanırsa sızıntı olur).
    df["income_group"] = pd.cut(
        df["monthly_income"],
        bins=[0, 25_000, 50_000, 100_000, np.inf],
        labels=["Low", "Middle", "Upper-Middle", "High"],
        right=False,
    ).astype("object")

    # customer_inactivity_flag: 30 günden uzun süredir işlem yapmamak,
    # dijital cüzdanlarda erken churn uyarısı olarak yaygın kullanılır.
    days = df["days_since_last_transaction"]
    df["customer_inactivity_flag"] = (days > 30).astype(float).where(days.notna())

    return df


# ---------------------------------------------------------------------------
# 4. Veri bölme ve pipeline
# ---------------------------------------------------------------------------
def split_dataset(df):
    """%70 train, %15 validation, %15 test (stratified)."""
    features = df[CONTINUOUS_FEATURES + BINARY_FEATURES + CATEGORICAL_FEATURES]
    target = df[TARGET]

    # Önce %70 train / %30 geçici ayır, sonra geçiciyi ikiye böl
    x_train, x_temp, y_train, y_temp = train_test_split(
        features, target, test_size=0.30, stratify=target, random_state=RANDOM_STATE
    )
    x_val, x_test, y_val, y_test = train_test_split(
        x_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=RANDOM_STATE
    )

    print_section("VERİ BÖLME (STRATIFIED)")
    for name, y_part in [("Train", y_train), ("Validation", y_val), ("Test", y_test)]:
        share = len(y_part) / len(target) * 100
        print(
            f"{name:<11}: {len(y_part):>5} satır (%{share:.0f}) | "
            f"churn oranı: %{y_part.mean() * 100:.2f}"
        )
    return x_train, x_val, x_test, y_train, y_val, y_test


def build_preprocessor():
    """Sayısal, ikili ve kategorik kolonlar için ayrı ön işleme adımları."""
    continuous_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),  # çarpık dağılımlara dayanıklı
            ("scaler", StandardScaler()),  # LR ve KNN ölçeğe duyarlıdır
        ]
    )
    binary_pipeline = Pipeline(
        steps=[("imputer", SimpleImputer(strategy="most_frequent"))]  # 0/1 korunur
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("continuous", continuous_pipeline, CONTINUOUS_FEATURES),
            ("binary", binary_pipeline, BINARY_FEATURES),
            ("categorical", categorical_pipeline, CATEGORICAL_FEATURES),
        ]
    )


def build_models():
    """Karşılaştırılacak modeller ve seçilme gerekçeleri.

    - Logistic Regression: Yorumlanabilir, hızlı, güçlü bir doğrusal baseline.
      Katsayıları finans tarafında açıklanabilirlik için değerlidir.
    - K-Nearest Neighbors: Parametrik olmayan, benzer müşterilerin davranışından
      öğrenen yöntem; doğrusal olmayan yerel örüntüleri yakalayabilir.
    - Decision Tree (bonus): Eşik tabanlı kurallar üretir ("30 günden fazla
      inaktif ve destek talebi var" gibi); iş birimlerine anlatması kolaydır.

    Churn azınlık sınıf olduğundan LR ve DT'de class_weight="balanced"
    kullanılır; KNN bu parametreyi desteklemez.
    """
    return {
        "Logistic Regression": LogisticRegression(
            max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE
        ),
        "K-Nearest Neighbors": KNeighborsClassifier(n_neighbors=15),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=5,
            min_samples_leaf=30,
            class_weight="balanced",
            random_state=RANDOM_STATE,
        ),
    }


def calculate_metrics(y_true, y_pred, y_proba):
    """Sınıflandırma metriklerini sözlük olarak döndürür (pozitif sınıf: churn=1)."""
    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "Recall": recall_score(y_true, y_pred, zero_division=0),
        "F1-Score": f1_score(y_true, y_pred, zero_division=0),
        "ROC-AUC": roc_auc_score(y_true, y_proba),
    }


def train_and_validate(x_train, y_train, x_val, y_val):
    """Her modeli kendi pipeline'ında eğitir ve validation setinde ölçer.

    Pipeline.fit sadece train verisi ile çağrılır; imputer, scaler ve encoder
    istatistiklerini yalnızca train'den öğrenir. predict çağrıları validation
    verisine sadece transform uygular.
    """
    print_section("MODEL EĞİTİMİ VE VALIDATION KARŞILAŞTIRMASI")
    fitted_pipelines = {}
    rows = []

    for name, model in build_models().items():
        pipeline = Pipeline(
            steps=[("preprocessor", build_preprocessor()), ("model", model)]
        )
        pipeline.fit(x_train, y_train)

        val_pred = pipeline.predict(x_val)
        val_proba = pipeline.predict_proba(x_val)[:, 1]
        metrics = calculate_metrics(y_val, val_pred, val_proba)

        train_f1 = f1_score(y_train, pipeline.predict(x_train))
        rows.append({"Model": name, **metrics, "Train F1": train_f1})
        fitted_pipelines[name] = pipeline

    results = (
        pd.DataFrame(rows)
        .set_index("Model")
        .sort_values("F1-Score", ascending=False)
    )
    print(results.round(4).to_string())
    return results, fitted_pipelines


def evaluate_on_test(pipeline, x_test, y_test):
    """Yalnızca seçilen model test setinde bir kez değerlendirilir."""
    test_pred = pipeline.predict(x_test)
    test_proba = pipeline.predict_proba(x_test)[:, 1]
    metrics = calculate_metrics(y_test, test_pred, test_proba)
    matrix = confusion_matrix(y_test, test_pred)
    return metrics, matrix, test_proba


# ---------------------------------------------------------------------------
# 5. Görselleştirme
# ---------------------------------------------------------------------------
def set_plot_style():
    plt.switch_backend("Agg")  # Grafikler ekrana açılmadan dosyaya kaydedilir
    sns.set_theme(style="white", context="notebook")
    plt.rcParams.update(
        {
            "figure.dpi": 110,
            "savefig.dpi": 160,
            "savefig.bbox": "tight",
            "font.size": 11,
            "axes.titlesize": 13,
            "axes.titleweight": "bold",
            "axes.titlepad": 14,
            "axes.labelcolor": COLOR_MUTED,
            "axes.edgecolor": COLOR_GRID,
            "xtick.color": COLOR_MUTED,
            "ytick.color": COLOR_MUTED,
            "text.color": COLOR_TEXT,
        }
    )


def add_synthetic_note(fig):
    fig.text(
        0.99, -0.02, "Synthetic data - for educational purposes",
        ha="right", va="top", fontsize=8, color=COLOR_MUTED,
    )


def plot_churn_distribution(df, path):
    counts = df[TARGET].value_counts().sort_index()
    labels = ["Retained (0)", "Churned (1)"]
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    bars = ax.bar(labels, counts.values, color=[COLOR_BLUE, COLOR_ORANGE], width=0.55)
    for bar, value in zip(bars, counts.values):
        ax.annotate(
            f"{value:,}  ({value / counts.sum():.1%})",
            (bar.get_x() + bar.get_width() / 2, bar.get_height()),
            ha="center", va="bottom", xytext=(0, 4), textcoords="offset points",
        )
    ax.set_title("Customer Churn Distribution")
    ax.set_ylabel("Number of customers")
    ax.set_ylim(0, counts.max() * 1.15)
    ax.yaxis.grid(True, color=COLOR_GRID)
    ax.set_axisbelow(True)
    sns.despine(left=True)
    add_synthetic_note(fig)
    fig.savefig(path)
    plt.close(fig)


def plot_correlation_matrix(df, path):
    columns = RAW_NUMERIC_COLUMNS + ["failed_transaction_ratio", TARGET]
    corr = df[columns].corr()
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
    diverging = LinearSegmentedColormap.from_list(
        "blue_gray_red", ["#1757ac", "#84b9f3", "#efefef", "#f29a9a", "#c42b2c"]
    )
    fig, ax = plt.subplots(figsize=(10, 8.5))
    sns.heatmap(
        corr, mask=mask, cmap=diverging, vmin=-1, vmax=1, center=0,
        annot=True, fmt=".2f", annot_kws={"size": 8}, linewidths=1.5,
        linecolor="white", square=True, cbar_kws={"shrink": 0.7, "label": "Pearson r"},
        ax=ax,
    )
    ax.set_title("Correlation Matrix of Numerical Features")
    ax.tick_params(axis="both", length=0)
    add_synthetic_note(fig)
    fig.savefig(path)
    plt.close(fig)


def plot_model_comparison(results, path):
    metrics = ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]
    models = list(results.index)
    x_positions = np.arange(len(metrics))
    width = 0.8 / len(models)

    fig, ax = plt.subplots(figsize=(10, 5))
    for i, model in enumerate(models):
        values = results.loc[model, metrics].values
        offset = (i - (len(models) - 1) / 2) * width
        bars = ax.bar(
            x_positions + offset, values, width * 0.92,
            label=model, color=MODEL_COLORS.get(model, COLOR_MUTED),
        )
        ax.bar_label(bars, fmt="%.2f", fontsize=8, padding=2, color=COLOR_TEXT)
    ax.set_xticks(x_positions, metrics)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Score (validation set)")
    ax.set_title("Model Comparison on Validation Set")
    ax.yaxis.grid(True, color=COLOR_GRID)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, ncol=len(models), loc="upper center")
    sns.despine(left=True)
    add_synthetic_note(fig)
    fig.savefig(path)
    plt.close(fig)


def plot_confusion_matrix(matrix, model_name, path):
    labels = ["Retained (0)", "Churned (1)"]
    total = matrix.sum()
    annotations = np.array(
        [[f"{value:,}\n({value / total:.1%})" for value in row] for row in matrix]
    )
    blues = LinearSegmentedColormap.from_list("blues", ["#eef5fe", "#519ced", "#0e3d7e"])
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        matrix, annot=annotations, fmt="", cmap=blues, cbar=False,
        linewidths=2, linecolor="white", xticklabels=labels, yticklabels=labels,
        annot_kws={"size": 12}, ax=ax,
    )
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("Actual label")
    ax.set_title(f"Confusion Matrix - {model_name} (Test Set)")
    ax.tick_params(axis="both", length=0)
    add_synthetic_note(fig)
    fig.savefig(path)
    plt.close(fig)


def plot_roc_curve(y_test, y_proba, model_name, path):
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    auc_value = roc_auc_score(y_test, y_proba)
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    ax.plot(fpr, tpr, color=COLOR_BLUE, linewidth=2,
            label=f"{model_name} (AUC = {auc_value:.3f})")
    ax.fill_between(fpr, tpr, alpha=0.08, color=COLOR_BLUE)
    ax.plot([0, 1], [0, 1], linestyle="--", color=COLOR_MUTED, linewidth=1,
            label="Random classifier (AUC = 0.500)")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate (Recall)")
    ax.set_title("ROC Curve (Test Set)")
    ax.grid(True, color=COLOR_GRID)
    ax.legend(frameon=False, loc="lower right")
    sns.despine()
    add_synthetic_note(fig)
    fig.savefig(path)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 6. Sonuç yorumu
# ---------------------------------------------------------------------------
def print_section(title):
    print("\n" + "=" * 72)
    print(title)
    print("=" * 72)


def get_top_coefficients(pipeline, top_n=5):
    """Logistic Regression için en etkili öznitelikleri döndürür."""
    model = pipeline.named_steps["model"]
    if not hasattr(model, "coef_"):
        return None
    names = pipeline.named_steps["preprocessor"].get_feature_names_out()
    coefs = pd.Series(model.coef_[0], index=names)
    return coefs.reindex(coefs.abs().sort_values(ascending=False).index).head(top_n)


def write_conclusion(results, best_name, test_metrics, matrix, best_pipeline):
    """Gerçek çalıştırma sonuçlarından otomatik yorum üretir."""
    print_section("SONUÇ VE YORUM")
    best = results.loc[best_name]
    others = results.drop(index=best_name)

    print(
        f"Validation F1-score'a göre en başarılı model: {best_name} "
        f"(F1 = {best['F1-Score']:.3f})."
    )
    for name, row in others.iterrows():
        diff = best["F1-Score"] - row["F1-Score"]
        print(
            f"- {name}: F1 = {row['F1-Score']:.3f} (fark {diff:+.3f}), "
            f"Recall = {row['Recall']:.3f}, Precision = {row['Precision']:.3f}"
        )

    tn, fp, fn, tp = matrix.ravel()
    print(
        f"\nTest setinde {best_name}: Accuracy = {test_metrics['Accuracy']:.3f}, "
        f"Precision = {test_metrics['Precision']:.3f}, "
        f"Recall = {test_metrics['Recall']:.3f}, "
        f"F1 = {test_metrics['F1-Score']:.3f}, ROC-AUC = {test_metrics['ROC-AUC']:.3f}."
    )
    print(
        f"Gerçek churn eden {tp + fn} müşterinin {tp} tanesi yakalandı, {fn} tanesi "
        f"kaçırıldı; {fp} müşteri gereksiz yere riskli olarak işaretlendi."
    )

    val_test_gap = best["F1-Score"] - test_metrics["F1-Score"]
    print(
        f"Validation ile test F1 arasındaki fark {val_test_gap:+.3f}; "
        + ("model genelleme açısından tutarlı." if abs(val_test_gap) < 0.05
           else "fark belirgin, model seçimi daha geniş doğrulama ile teyit edilmeli.")
    )

    print("\nNeden bu model?")
    model_notes = {
        "Logistic Regression": (
            "Churn riski davranış değişkenleriyle büyük ölçüde monoton (artan / "
            "azalan) ilişkili; doğrusal karar sınırı bu yapıyı az varyansla "
            "yakalıyor ve class_weight='balanced' churn sınıfında recall'u artırıyor."
        ),
        "Decision Tree": (
            "Ağaç, eşik tabanlı etkileri (uzun inaktivite, yüksek hata oranı) "
            "kural olarak yakaladı; class_weight ile azınlık sınıfı dengelendi."
        ),
        "K-Nearest Neighbors": (
            "Benzer müşterilerin yerel davranış örüntüleri ayırt ediciydi; "
            "ölçeklenmiş öznitelikler mesafe hesabını anlamlı kıldı."
        ),
    }
    print(f"- {model_notes.get(best_name, '')}")

    # Diğer modellerin zayıf kaldığı noktayı metriklerden çıkar
    for name, row in others.iterrows():
        if row["Recall"] < best["Recall"] - 0.10:
            print(
                f"- {name} yüksek precision ({row['Precision']:.3f}) ama düşük "
                f"recall ({row['Recall']:.3f}) üretti: çoğunluk sınıfına yaslanıp "
                "churn eden müşterilerin çoğunu kaçırdı."
            )
        elif row["Precision"] < best["Precision"] - 0.03:
            print(
                f"- {name} benzer recall ({row['Recall']:.3f}) ama daha düşük "
                f"precision ({row['Precision']:.3f}) üretti: daha fazla yanlış alarm."
            )
        if row["Train F1"] - row["F1-Score"] > 0.10:
            print(
                f"- {name} train/validation F1 farkı "
                f"{row['Train F1'] - row['F1-Score']:+.3f}: aşırı öğrenme belirtisi."
            )

    overfit_gap = best["Train F1"] - best["F1-Score"]
    print(f"- Train-validation F1 farkı: {overfit_gap:+.3f} (aşırı öğrenme kontrolü).")

    top_coefs = get_top_coefficients(best_pipeline)
    if top_coefs is not None:
        print("\nEn etkili öznitelikler (standartlaştırılmış LR katsayıları):")
        for feature, value in top_coefs.items():
            direction = "churn riskini artırıyor" if value > 0 else "churn riskini azaltıyor"
            print(f"  {feature:<45} {value:+.3f}  -> {direction}")

    print(
        "\nNot: Sonuçlar sentetik veriye aittir; gerçek bir FinTech verisinde "
        "performans ve önemli öznitelikler farklılık gösterebilir."
    )


# ---------------------------------------------------------------------------
# Ana akış
# ---------------------------------------------------------------------------
def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    set_plot_style()

    raw_df = load_or_create_dataset()
    explore_dataset(raw_df)

    df = engineer_features(clean_invalid_values(raw_df))
    print_section("ÖZNİTELİK MÜHENDİSLİĞİ")
    new_features = [
        "failed_transaction_ratio", "support_ticket_exists", "customer_tenure_years",
        "income_group", "customer_inactivity_flag",
    ]
    print(df[new_features].head().to_string())
    print(f"\nModelde kullanılmayan kolonlar: {ID_COLUMN}, subscription_months "
          "(yerine customer_tenure_years)")

    plot_churn_distribution(df, OUTPUT_DIR / "churn_distribution.png")
    plot_correlation_matrix(df, OUTPUT_DIR / "correlation_matrix.png")

    x_train, x_val, x_test, y_train, y_val, y_test = split_dataset(df)
    results, pipelines = train_and_validate(x_train, y_train, x_val, y_val)
    plot_model_comparison(results, OUTPUT_DIR / "model_comparison.png")

    best_name = results["F1-Score"].idxmax()
    best_pipeline = pipelines[best_name]

    print_section(f"TEST SETİ DEĞERLENDİRMESİ - {best_name}")
    test_metrics, matrix, test_proba = evaluate_on_test(best_pipeline, x_test, y_test)
    for metric, value in test_metrics.items():
        print(f"{metric:<10}: {value:.4f}")
    print("\nConfusion matrix [[TN, FP], [FN, TP]]:")
    print(matrix)

    plot_confusion_matrix(matrix, best_name, OUTPUT_DIR / "confusion_matrix.png")
    plot_roc_curve(y_test, test_proba, best_name, OUTPUT_DIR / "roc_curve.png")

    write_conclusion(results, best_name, test_metrics, matrix, best_pipeline)
    print(f"\n[Bilgi] Grafikler kaydedildi: {OUTPUT_DIR.relative_to(BASE_DIR)}/")


if __name__ == "__main__":
    main()
