# -*- coding: utf-8 -*-
"""
Proyecto: Fraude financiero, abandono de clientes (churn) y estabilidad de red electrica
Materia: Dispositivos Inteligentes  |  Grupo: IDGS17  |  UTEQ

Bases de datos (SQLite):
    fintech_fraud.db        -> Deteccion de fraude con tarjeta
    ecommerce_churn_ltv.db  -> Abandono de clientes (riesgo 0, 1, 2)
    smart_grid_energy.db    -> Estabilidad de red electrica (nominal, elevada, critica)

Fases:
    Fase 1  ETL (limpieza + ruido gaussiano de varianza sigma^2)
    Fase 2  Caracterizacion de variables
    Fase 3  Entrenamiento, epocas y resultados
            - Regresion Logistica : max_iter entre 150 y 300
            - XGBoost             : hasta 1000 arboles, learning_rate = 0.05
            - Red neuronal (backpropagation) : minimo 50 epocas (120 en la red electrica)

Uso:
    python proyecto_fraude_churn_red.py            -> busca las bases .db automaticamente
                                                      (si falta alguna, abre el selector multiple)
    python proyecto_fraude_churn_red.py --carpeta RUTA   -> busca tambien en esa carpeta
    python proyecto_fraude_churn_red.py --solo fraude|churn|red
Las graficas se MUESTRAN en pantalla (plt.show); no se guardan archivos de imagen.
"""
import os
import sys
import time
import copy
import argparse
import sqlite3
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import chi2_contingency
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.decomposition import PCA
from sklearn.metrics import (average_precision_score, roc_auc_score, precision_recall_curve,
                             roc_curve, f1_score, confusion_matrix, recall_score,
                             precision_score, log_loss, accuracy_score)
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

# ----------------------------------------------------------------------------------
# CONFIGURACION GLOBAL
# ----------------------------------------------------------------------------------
SEMILLA = 42
ALFA_RUIDO = 0.05            # sigma_ruido = ALFA_RUIDO * desviacion_estandar  (varianza = sigma^2)
CENTINELAS = [-999, 999999.9]
LR_ITER = 300                # Regresion Logistica: 150 - 300 iteraciones maximas
LR_ITER_PRUEBAS = [150, 225, 300]
XGB_ARBOLES = 1000           # techo de 800 - 1000 arboles
XGB_LR = 0.05
EPOCAS_FRAUDE = 80           # red neuronal (minimo 50)
EPOCAS_CHURN = 60
EPOCAS_RED = 120             # red electrica: mas de 120 epocas
RESULTADOS = {"figuras": []}  # diccionario global con las metricas para el reporte
rng = np.random.default_rng(SEMILLA)
plt.rcParams.update({"figure.dpi": 100, "axes.grid": True, "grid.alpha": 0.25,
                     "axes.spines.top": False, "axes.spines.right": False})


# ----------------------------------------------------------------------------------
# UTILIDADES
# ----------------------------------------------------------------------------------
BASES = {"fraude": "fintech_fraud.db", "churn": "ecommerce_churn_ltv.db", "red": "smart_grid_energy.db"}


def buscar_archivos(carpeta_extra=None, profundidad=4):
    """Busca automaticamente las bases .db (script, carpeta actual, Descargas, Escritorio, Documentos)."""
    base = os.path.dirname(os.path.abspath(__file__))
    home = os.path.expanduser("~")
    raices = [carpeta_extra, base, os.getcwd()] + [os.path.join(home, d) for d in
              ["Downloads", "Descargas", "Desktop", "Escritorio", "Documents", "Documentos"]]
    hallados = {}
    for raiz in [r for r in raices if r and os.path.isdir(r)]:
        nivel0 = raiz.rstrip(os.sep).count(os.sep)
        for carpeta, subs, archivos in os.walk(raiz):
            subs[:] = [d for d in subs if not d.startswith(".") and d not in
                       ("site-packages", "node_modules", "__pycache__", "AppData")]
            if carpeta.count(os.sep) - nivel0 >= profundidad:
                subs[:] = []
            for clave, nombre in BASES.items():
                if clave not in hallados and nombre in archivos:
                    hallados[clave] = os.path.join(carpeta, nombre)
        if len(hallados) == len(BASES):
            break
    return hallados


def seleccionar_archivos():
    """Selector de archivos (se pueden elegir varios a la vez)."""
    try:
        import tkinter as tk
        from tkinter import filedialog
        raiz = tk.Tk()
        raiz.withdraw()
        raiz.attributes("-topmost", True)
        rutas = filedialog.askopenfilenames(
            title="Selecciona las bases de datos (.db) - puedes elegir varias",
            filetypes=[("Bases SQLite", "*.db *.sqlite *.sqlite3"), ("Todos", "*.*")])
        raiz.destroy()
        return list(rutas)
    except Exception:
        print("No fue posible abrir el selector grafico. Escribe las rutas separadas por ;")
        return [r.strip() for r in input("Rutas: ").split(";") if r.strip()]


def mostrar(nombre):
    """Muestra la figura actual en pantalla (sin guardarla) y registra su nombre."""
    RESULTADOS["figuras"].append(nombre)
    plt.tight_layout()
    plt.show()


def titulo(txt):
    print("\n" + "=" * 90 + f"\n{txt}\n" + "=" * 90)


def a_json(o):
    if isinstance(o, dict):
        return {str(k): a_json(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [a_json(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return a_json(o.tolist())
    return o


def limpiar_num(serie, minimo=None, maximo=None):
    """Convierte a numerico, elimina centinelas (-999, 999999.9) y valores fuera de rango."""
    s = pd.to_numeric(serie.astype(str).str.replace("V", "", regex=False).str.strip(), errors="coerce")
    s = s.mask(s.isin(CENTINELAS))
    if minimo is not None:
        s = s.mask(s < minimo)
    if maximo is not None:
        s = s.mask(s > maximo)
    return s


def conteo_sucios(serie):
    s = pd.to_numeric(serie.astype(str).str.replace("V", "", regex=False).str.strip(), errors="coerce")
    return {"nulos": int(s.isna().sum()), "centinelas": int(s.isin(CENTINELAS).sum())}


def texto_norm(serie, mayus=False):
    s = serie.astype("string").str.strip()
    s = s.str.upper() if mayus else s.str.lower()
    return s.fillna("desconocido") if not mayus else s.fillna("DESCONOCIDO")


def agregar_ruido(df, columnas, alfa=ALFA_RUIDO):
    """Ruido gaussiano N(0, sigma^2) con sigma = alfa * desviacion estandar de la columna."""
    sig = df[columnas].std().values * alfa
    df[columnas] = df[columnas] + rng.normal(0, 1, size=(len(df), len(columnas))) * sig
    return df


def nombre_dummies(df, cols):
    return pd.get_dummies(df, columns=cols, prefix_sep="=", dtype=float)


# ----------------------------------------------------------------------------------
# MODELOS (comunes a las tres bases)
# ----------------------------------------------------------------------------------
def entrenar_logistica(Xtr, ytr, Xva, yva):
    """Regresion Logistica con 150-300 iteraciones maximas (estudio de convergencia)."""
    estudio = []
    mejor = None
    for it in LR_ITER_PRUEBAS:
        m = LogisticRegression(max_iter=it, C=1.0, solver="lbfgs", random_state=SEMILLA)
        m.fit(Xtr, ytr)
        vl = log_loss(yva, m.predict_proba(Xva))
        estudio.append({"max_iter": it, "n_iter_real": int(np.max(m.n_iter_)),
                        "val_logloss": float(vl), "convergio": bool(np.max(m.n_iter_) < it)})
        mejor = m
    return mejor, estudio


def entrenar_xgb(Xtr, ytr, Xva, yva):
    """XGBoost con techo de 1000 arboles, learning_rate=0.05 y parada temprana (50 rondas)."""
    k = len(np.unique(ytr))
    m = XGBClassifier(n_estimators=XGB_ARBOLES, learning_rate=XGB_LR, max_depth=6,
                      subsample=0.8, colsample_bytree=0.8, min_child_weight=3,
                      tree_method="hist", n_jobs=-1, random_state=SEMILLA,
                      eval_metric="logloss" if k == 2 else "mlogloss",
                      early_stopping_rounds=50)
    m.fit(Xtr, ytr, eval_set=[(Xtr, ytr), (Xva, yva)], verbose=False)
    ev = m.evals_result()
    claves = list(ev.keys())
    hist = {"train_loss": ev[claves[0]][list(ev[claves[0]].keys())[0]],
            "val_loss": ev[claves[1]][list(ev[claves[1]].keys())[0]]}
    return m, hist, int(m.best_iteration) + 1


def entrenar_nn(Xtr, ytr, Xva, yva, epocas, ocultas=(64, 32), lote=512):
    """Red neuronal con backpropagation (Adam). Una llamada a partial_fit = 1 epoca."""
    clases = np.unique(ytr)
    nn = MLPClassifier(hidden_layer_sizes=ocultas, solver="adam", learning_rate_init=1e-3,
                       batch_size=lote, alpha=1e-5, random_state=SEMILLA)
    sub = rng.choice(len(Xtr), size=min(60000, len(Xtr)), replace=False)
    hist = {"train_loss": [], "val_loss": []}
    mejor, mejor_ep, mejor_modelo = np.inf, 0, None
    for ep in range(1, epocas + 1):
        nn.partial_fit(Xtr, ytr, classes=clases)
        tl = log_loss(ytr[sub], nn.predict_proba(Xtr[sub]), labels=clases)
        vl = log_loss(yva, nn.predict_proba(Xva), labels=clases)
        hist["train_loss"].append(float(tl))
        hist["val_loss"].append(float(vl))
        if vl < mejor:
            mejor, mejor_ep, mejor_modelo = vl, ep, copy.deepcopy(nn)
        if ep % 10 == 0 or ep == 1:
            print(f"   epoca {ep:3d}/{epocas}  train_loss={tl:.4f}  val_loss={vl:.4f}")
    return mejor_modelo, hist, mejor_ep


def epoca_sobreajuste(hist, paciencia=3):
    """Epoca exacta en la que val_loss empieza a divergir de train_loss.
    Definicion: primera epoca posterior al minimo de val_loss tras la cual val_loss sube
    durante `paciencia` epocas consecutivas mientras train_loss sigue bajando."""
    vl, tl = np.array(hist["val_loss"]), np.array(hist["train_loss"])
    mejor = int(np.argmin(vl))
    for e in range(mejor, len(vl) - paciencia):
        if all(vl[e + j + 1] > vl[e + j] for j in range(paciencia)) and tl[e + paciencia] < tl[e]:
            return mejor + 1, e + 1
    return mejor + 1, mejor + 1


def curva_aprendizaje(hist_nn, hist_xgb, mejor_nn, mejor_xgb, nombre, ep_sobre=None):
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    e = np.arange(1, len(hist_nn["train_loss"]) + 1)
    ax[0].plot(e, hist_nn["train_loss"], label="train_loss")
    ax[0].plot(e, hist_nn["val_loss"], label="val_loss")
    ax[0].axvline(mejor_nn, color="g", ls="--", label=f"minimo val_loss (ep {mejor_nn})")
    if ep_sobre is not None and ep_sobre != mejor_nn:
        ax[0].axvline(ep_sobre, color="r", ls=":", label=f"inicio sobreajuste (ep {ep_sobre})")
    ax[0].set(title="Red neuronal: perdida por epoca", xlabel="Epoca", ylabel="Log-loss")
    ax[0].legend(fontsize=8)
    t = np.arange(1, len(hist_xgb["train_loss"]) + 1)
    ax[1].plot(t, hist_xgb["train_loss"], label="train")
    ax[1].plot(t, hist_xgb["val_loss"], label="validacion")
    ax[1].axvline(mejor_xgb, color="g", ls="--", label=f"mejor iteracion ({mejor_xgb})")
    ax[1].set(title="XGBoost (lr=0.05): perdida por arbol", xlabel="Arboles", ylabel="Log-loss")
    ax[1].legend(fontsize=8)
    mostrar(nombre)



def ablacion_ruido(X, limpio, cols_ruido, i_tr, i_va, i_te, y, nombre):
    """Efecto del ruido: XGBoost entrenado con las variables SIN ruido vs CON ruido."""
    Xc = X.copy()
    Xc[cols_ruido] = limpio[cols_ruido].values
    m, _, it = entrenar_xgb(Xc.iloc[i_tr], y[i_tr], Xc.iloc[i_va], y[i_va])
    if len(np.unique(y)) == 2:
        p = m.predict_proba(Xc.iloc[i_te])[:, 1]
        out = {"pr_auc_sin_ruido": float(average_precision_score(y[i_te], p)),
               "roc_auc_sin_ruido": float(roc_auc_score(y[i_te], p)), "arboles": it}
    else:
        out = {"macro_f1_sin_ruido": macro_f1(y[i_te], m.predict(Xc.iloc[i_te])), "arboles": it}
    RESULTADOS[nombre] = out
    print("Ablacion de ruido:", out)

# ==================================================================================
#                         A)  DETECCION DE FRAUDE  (fintech_fraud.db)
# ==================================================================================
def etl_fraude(ruta):
    titulo("FASE 1 (ETL) - fintech_fraud.db")
    con = sqlite3.connect(ruta)
    tx = pd.read_sql("SELECT * FROM transacciones WHERE tx_id % 12 = 0", con)
    cli = pd.read_sql("SELECT * FROM clientes", con)
    com = pd.read_sql("SELECT * FROM comercios", con)
    con.close()

    calidad = {
        "filas_tx_muestra": len(tx), "duplicados_tx": int(tx.duplicated("tx_id").sum()),
        "monto": conteo_sucios(tx["monto"]),
        "moneda_nula": int(tx["moneda"].isna().sum()), "dispositivo_nulo": int(tx["dispositivo"].isna().sum()),
        "dup_clientes": int(cli.duplicated("client_id").sum()), "dup_comercios": int(com.duplicated("merchant_id").sum()),
        "ingreso_nulo": int(cli["ingreso_anual"].isna().sum()), "score_nulo": int(cli["score_buro"].isna().sum()),
        "variantes_segmento": int(cli["segmento"].nunique()), "variantes_pais": int(com["pais"].nunique()),
        "variantes_mcc": int(com["categoria_mcc"].nunique()), "variantes_dispositivo": int(tx["dispositivo"].nunique()),
    }
    monto_antes = tx["monto"].copy()
    print(calidad)

    tx = tx.drop_duplicates("tx_id").copy()
    cli = cli.drop_duplicates("client_id").copy()
    com = com.drop_duplicates("merchant_id").copy()

    # --- limpieza de transacciones
    tx["monto"] = limpiar_num(tx["monto"], minimo=0.01)
    tx["monto"] = tx["monto"].clip(upper=tx["monto"].quantile(0.999))
    tx["monto_imputado"] = tx["monto"].isna().astype(float)
    tx["monto"] = tx["monto"].fillna(tx["monto"].median())
    tx["moneda"] = texto_norm(tx["moneda"], mayus=True)
    tx["dispositivo"] = texto_norm(tx["dispositivo"])
    tx["intentos_pin"] = limpiar_num(tx["intentos_pin"], 0, 10).fillna(0)
    tx["timestamp"] = pd.to_datetime(tx["timestamp"], errors="coerce")
    tx = tx.dropna(subset=["timestamp"])
    # --- limpieza de clientes y comercios
    cli["segmento"] = texto_norm(cli["segmento"])
    cli["ingreso_anual"] = limpiar_num(cli["ingreso_anual"], 1).fillna(cli["ingreso_anual"].median())
    cli["score_buro"] = limpiar_num(cli["score_buro"], 300, 900)
    cli["score_buro"] = cli["score_buro"].fillna(cli["score_buro"].median())
    cli["edad"] = limpiar_num(cli["edad"], 18, 100).fillna(cli["edad"].median())
    com["categoria_mcc"] = texto_norm(com["categoria_mcc"])
    com["pais"] = texto_norm(com["pais"], mayus=True)
    com["riesgo_historico"] = limpiar_num(com["riesgo_historico"], 0, 1)
    com["riesgo_historico"] = com["riesgo_historico"].fillna(com["riesgo_historico"].median())

    df = tx.merge(cli, on="client_id", how="left").merge(com, on="merchant_id", how="left", suffixes=("", "_com"))
    df["segmento"] = df["segmento"].fillna("desconocido")
    df["categoria_mcc"] = df["categoria_mcc"].fillna("desconocido")
    df["pais"] = df["pais"].fillna("DESCONOCIDO")
    for c in ["edad", "ingreso_anual", "score_buro", "antiguedad_meses", "riesgo_historico"]:
        df[c] = df[c].fillna(df[c].median())

    # --- ingenieria de variables
    df["hora"] = df["timestamp"].dt.hour
    df["dia_semana"] = df["timestamp"].dt.dayofweek
    df["madrugada"] = df["hora"].between(0, 5).astype(float)
    df["fin_semana"] = (df["dia_semana"] >= 5).astype(float)
    df["log_monto"] = np.log1p(df["monto"])
    df["monto_sobre_ingreso"] = df["monto"] / (df["ingreso_anual"] / 12.0)
    calidad["filas_final"] = len(df)
    calidad["tasa_fraude"] = float(df["is_fraud"].mean())

    # --- ruido gaussiano (varianza sigma^2) sobre las variables continuas
    num = ["log_monto", "monto_sobre_ingreso", "edad", "ingreso_anual", "score_buro",
           "antiguedad_meses", "riesgo_historico"]
    limpio = df[num].copy()
    df = agregar_ruido(df, num)
    for c in ["ingreso_anual", "antiguedad_meses", "riesgo_historico", "monto_sobre_ingreso"]:
        df[c] = df[c].clip(lower=0)
    df["edad"] = df["edad"].clip(18, 100)
    df["score_buro"] = df["score_buro"].clip(300, 900)
    calidad["ruido_alfa"] = ALFA_RUIDO
    RESULTADOS["fraude_calidad"] = calidad
    return df, monto_antes, num, limpio


def correr_fraude(ruta):
    t0 = time.time()
    df, monto_antes, num, limpio = etl_fraude(ruta)

    # ------------------ FASE 2: caracterizacion
    titulo("FASE 2 - Caracterizacion de variables (fraude)")
    desc = df[["monto", "edad", "ingreso_anual", "score_buro", "antiguedad_meses", "riesgo_historico",
               "intentos_pin"]].describe().T[["mean", "std", "min", "50%", "max"]]
    print(desc.round(2))
    RESULTADOS["fraude_descriptivo"] = desc.round(3).to_dict("index")
    print("Tasa de fraude:", df["is_fraud"].mean())

    fig, ax = plt.subplots(1, 3, figsize=(14, 3.8))
    ax[0].hist(monto_antes[(monto_antes > -2000) & (monto_antes < 5000)], bins=80, color="tab:red", alpha=.7)
    ax[0].set(title="Monto ANTES del ETL (con centinelas)", xlabel="monto")
    ax[1].hist(np.log1p(df["monto"]), bins=60, color="tab:blue", alpha=.8)
    ax[1].set(title="log(1+monto) DESPUES del ETL", xlabel="log_monto")
    df["is_fraud"].value_counts().sort_index().plot.bar(ax=ax[2], color=["tab:green", "tab:red"])
    ax[2].set(title="Clases (0 legitima, 1 fraude)", xlabel="is_fraud", ylabel="transacciones")
    mostrar("fraude_distribucion_monto_clases")

    fig, ax = plt.subplots(1, 3, figsize=(14, 3.8))
    df.groupby("hora")["is_fraud"].mean().mul(100).plot(ax=ax[0], marker="o")
    ax[0].set(title="Fraude (%) por hora del dia", xlabel="hora", ylabel="% fraude")
    df.groupby("categoria_mcc")["is_fraud"].mean().mul(100).sort_values().plot.barh(ax=ax[1], color="tab:purple")
    ax[1].set(title="Fraude (%) por MCC", xlabel="% fraude")
    df.groupby("dispositivo")["is_fraud"].mean().mul(100).sort_values().plot.barh(ax=ax[2], color="tab:orange")
    ax[2].set(title="Fraude (%) por dispositivo", xlabel="% fraude")
    mostrar("fraude_tasa_por_hora_mcc_dispositivo")

    # ------------------ FASE 3: entrenamiento
    titulo("FASE 3 - Entrenamiento (fraude)")
    mcc_riesgo = df.groupby("categoria_mcc")["is_fraud"].mean().sort_values(ascending=False).index[:2].tolist()
    p90 = df["monto"].quantile(0.90)
    df["mcc_alto_riesgo"] = df["categoria_mcc"].isin(mcc_riesgo).astype(float)
    df["monto_alto"] = (df["monto"] > p90).astype(float)
    RESULTADOS["fraude_mcc_riesgo"] = mcc_riesgo
    RESULTADOS["fraude_p90_monto"] = float(p90)

    cat = ["moneda", "dispositivo", "segmento", "categoria_mcc", "pais"]
    base = ["log_monto", "monto_sobre_ingreso", "hora", "madrugada", "fin_semana", "intentos_pin",
            "edad", "ingreso_anual", "score_buro", "antiguedad_meses", "riesgo_historico", "monto_imputado"]
    X = nombre_dummies(df[base + cat], cat)
    y = df["is_fraud"].astype(int).values
    flags = df[["monto_alto", "madrugada", "mcc_alto_riesgo"]].copy()
    idx = np.arange(len(X))
    i_tr, i_tmp = train_test_split(idx, test_size=0.4, stratify=y, random_state=SEMILLA)
    i_va, i_te = train_test_split(i_tmp, test_size=0.5, stratify=y[i_tmp], random_state=SEMILLA)
    esc = StandardScaler().fit(X.iloc[i_tr])
    Xs = esc.transform(X)
    print("Tamanos train/val/test:", len(i_tr), len(i_va), len(i_te), " | variables:", X.shape[1])
    RESULTADOS["fraude_split"] = [len(i_tr), len(i_va), len(i_te), X.shape[1]]

    print("\n[Regresion Logistica]")
    lr, estudio_lr = entrenar_logistica(Xs[i_tr], y[i_tr], Xs[i_va], y[i_va])
    print(estudio_lr)
    print("\n[XGBoost]")
    xgb, h_xgb, mejor_xgb = entrenar_xgb(X.iloc[i_tr], y[i_tr], X.iloc[i_va], y[i_va])
    print("mejor iteracion:", mejor_xgb)
    print("\n[Red neuronal]")
    nn, h_nn, mejor_nn = entrenar_nn(Xs[i_tr], y[i_tr], Xs[i_va], y[i_va], EPOCAS_FRAUDE)
    ep_min, ep_sobre = epoca_sobreajuste(h_nn)
    print(f"Minimo val_loss en epoca {ep_min}; sobreajuste (divergencia sostenida) desde epoca {ep_sobre}")

    modelos = {
        "Regresion Logistica": (lr.predict_proba(Xs[i_va])[:, 1], lr.predict_proba(Xs[i_te])[:, 1]),
        "XGBoost": (xgb.predict_proba(X.iloc[i_va])[:, 1], xgb.predict_proba(X.iloc[i_te])[:, 1]),
        "Red Neuronal": (nn.predict_proba(Xs[i_va])[:, 1], nn.predict_proba(Xs[i_te])[:, 1]),
    }
    yv, yt = y[i_va], y[i_te]
    res = {}
    for nom, (pv, pt) in modelos.items():
        fpr, tpr, thr = roc_curve(yt, pt)
        # umbral elegido en VALIDACION: el mas alto con recall >= 80% y FPR < 1.5%
        fv, tv, thv = roc_curve(yv, pv)
        ok = np.where((tv >= 0.80) & (fv < 0.015))[0]
        if len(ok):
            u, factible = float(thv[ok[0]]), True
        else:
            # no es factible: se reporta el umbral que da FPR<1.5% con mayor recall posible
            j = np.where(fv < 0.015)[0]
            u, factible = float(thv[j[-1]]), False
        bt = (pt >= u).astype(int)
        tn, fp, fn, tp = confusion_matrix(yt, bt, labels=[0, 1]).ravel()
        r = {"pr_auc": float(average_precision_score(yt, pt)), "roc_auc": float(roc_auc_score(yt, pt)),
             "umbral": u, "factible": factible, "recall": float(tp / (tp + fn)), "fpr": float(fp / (fp + tn)),
             "precision": float(tp / max(tp + fp, 1)),
             "recall_a_fpr15": float(np.interp(0.015, fpr, tpr)),
             "fpr_a_recall80": float(fpr[np.searchsorted(tpr, 0.80)]) if tpr.max() >= 0.8 else 1.0}
        for u_fijo in (0.65, 0.82):
            b = (pt >= u_fijo).astype(int)
            tn, fp, fn, tp = confusion_matrix(yt, b, labels=[0, 1]).ravel()
            r[f"u{u_fijo}"] = {"recall": float(tp / max(tp + fn, 1)), "fpr": float(fp / (fp + tn)),
                               "precision": float(tp / max(tp + fp, 1))}
        res[nom] = r
        print(nom, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items() if not isinstance(v, dict)})
        print("   u=0.65:", r["u0.65"], " u=0.82:", r["u0.82"])
    RESULTADOS["fraude_modelos"] = res
    RESULTADOS["fraude_lr_convergencia"] = estudio_lr
    RESULTADOS["fraude_xgb_mejor_iter"] = mejor_xgb
    RESULTADOS["fraude_nn"] = {"mejor_epoca": ep_min, "epoca_sobreajuste": ep_sobre,
                               "train_loss_final": h_nn["train_loss"][-1], "val_loss_final": h_nn["val_loss"][-1],
                               "val_loss_min": min(h_nn["val_loss"]), "train_loss_min": min(h_nn["train_loss"]),
                               "historial": h_nn}
    curva_aprendizaje(h_nn, h_xgb, mejor_nn, mejor_xgb, "fraude_curvas_aprendizaje", ep_sobre)
    ablacion_ruido(X, limpio, num, i_tr, i_va, i_te, y, "fraude_ablacion_ruido")

    # --- Curvas PR y ROC
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    for nom, (pv, pt) in modelos.items():
        p, r_, _ = precision_recall_curve(yt, pt)
        ax[0].plot(r_, p, label=f"{nom} (PR-AUC={res[nom]['pr_auc']:.3f})")
        fpr, tpr, _ = roc_curve(yt, pt)
        ax[1].plot(fpr * 100, tpr, label=f"{nom}")
    ax[0].set(title="Curva Precision-Recall (prueba)", xlabel="Recall", ylabel="Precision")
    ax[0].legend(fontsize=8)
    ax[1].axvline(1.5, color="r", ls="--", label="FPR = 1.5%")
    ax[1].axhline(0.80, color="g", ls="--", label="Recall = 80%")
    ax[1].set(title="ROC (FPR en %)", xlabel="Tasa de falsos positivos (%)", ylabel="Recall (TPR)",
              xlim=(0, 10))
    ax[1].legend(fontsize=8)
    mostrar("fraude_curvas_pr_roc")

    # --- Recall y FPR frente al umbral (modelo XGBoost)
    pt_x = modelos["XGBoost"][1]
    ths = np.linspace(0.05, 0.95, 91)
    rec = [(pt_x[yt == 1] >= t).mean() for t in ths]
    fpr_t = [(pt_x[yt == 0] >= t).mean() for t in ths]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(ths, rec, label="Recall (fraude capturado)")
    ax.plot(ths, np.array(fpr_t) * 100 / 100, label="FPR (clientes legitimos bloqueados)")
    ax.axhline(0.80, color="g", ls="--", lw=1)
    ax.axhline(0.015, color="r", ls="--", lw=1)
    for u in (0.65, 0.82):
        ax.axvline(u, color="gray", ls=":")
    ax.set(title="XGBoost: Recall y FPR vs umbral", xlabel="Umbral de probabilidad", ylabel="Tasa")
    ax.legend(fontsize=8)
    mostrar("fraude_umbral_operativo")

    # --- Interacciones: SHAP interaction values de XGBoost + tasa de fraude por combinacion
    import xgboost as xgb_lib
    sub = rng.choice(i_te, size=800, replace=False)
    inter = xgb.get_booster().predict(xgb_lib.DMatrix(X.iloc[sub]), pred_interactions=True)
    m_abs = np.abs(inter[:, :-1, :-1]).mean(0)
    nombres = X.columns.tolist()
    pares = []
    for i in range(len(nombres)):
        for j in range(i + 1, len(nombres)):
            pares.append((nombres[i], nombres[j], float(2 * m_abs[i, j])))
    pares.sort(key=lambda t: -t[2])
    top = pares[:8]
    RESULTADOS["fraude_interacciones"] = top
    print("Top interacciones (|SHAP interaction|):", top[:5])

    fl = flags.iloc[i_te].copy()
    fl["fraude"] = yt
    fl["p_lr"] = modelos["Regresion Logistica"][1]
    fl["p_xgb"] = modelos["XGBoost"][1]
    fl["p_nn"] = modelos["Red Neuronal"][1]
    fl["n_riesgo"] = fl[["monto_alto", "madrugada", "mcc_alto_riesgo"]].sum(axis=1)
    tabla = fl.groupby("n_riesgo").agg(n=("fraude", "size"), fraude_pct=("fraude", lambda s: 100 * s.mean()),
                                       p_lr=("p_lr", "mean"), p_xgb=("p_xgb", "mean"), p_nn=("p_nn", "mean"))
    print(tabla.round(3))
    RESULTADOS["fraude_tabla_riesgo"] = tabla.round(4).to_dict("index")
    triple = (fl["n_riesgo"] == 3)
    mask3 = fl["n_riesgo"] >= 2
    RESULTADOS["fraude_triple"] = {
        "n_triple": int(triple.sum()), "fraude_triple_pct": float(100 * fl.loc[triple, "fraude"].mean()) if triple.sum() else None,
        "n_dos_mas": int(mask3.sum()),
        "ap_lr_dos_mas": float(average_precision_score(fl.loc[mask3, "fraude"], fl.loc[mask3, "p_lr"])),
        "ap_xgb_dos_mas": float(average_precision_score(fl.loc[mask3, "fraude"], fl.loc[mask3, "p_xgb"])),
        "ap_nn_dos_mas": float(average_precision_score(fl.loc[mask3, "fraude"], fl.loc[mask3, "p_nn"])),
    }
    # impacto: tasa de fraude por combinacion exacta
    comb = fl.groupby(["monto_alto", "madrugada", "mcc_alto_riesgo"])["fraude"].agg(["size", "mean"])
    comb["mean"] *= 100
    RESULTADOS["fraude_combinaciones"] = {f"{int(a)}{int(b)}{int(c)}": [int(r['size']), float(r['mean'])]
                                           for (a, b, c), r in comb.iterrows()}

    fig, ax = plt.subplots(1, 2, figsize=(13, 4))
    etq = [f"{a}\n x {b}" for a, b, _ in top]
    ax[0].barh(range(len(top)), [t[2] for t in top][::-1], color="tab:blue")
    ax[0].set_yticks(range(len(top)))
    ax[0].set_yticklabels(etq[::-1], fontsize=7)
    ax[0].set(title="Interacciones mas fuertes (XGBoost)", xlabel="|valor de interaccion SHAP| medio")
    tabla["fraude_pct"].plot.bar(ax=ax[1], color="tab:red")
    ax[1].set(title="Fraude (%) segun # de factores de riesgo\n(monto alto, madrugada, MCC alto riesgo)",
              xlabel="Factores de riesgo presentes", ylabel="% fraude")
    mostrar("fraude_interacciones_no_linealidad")
    RESULTADOS["fraude_tiempo_s"] = time.time() - t0


# ==================================================================================
#                      B)  ABANDONO DE CLIENTES  (ecommerce_churn_ltv.db)
# ==================================================================================
def etl_churn(ruta):
    titulo("FASE 1 (ETL) - ecommerce_churn_ltv.db")
    con = sqlite3.connect(ruta)
    us = pd.read_sql("SELECT * FROM usuarios WHERE user_id % 8 = 0", con)
    se = pd.read_sql("SELECT * FROM sesiones_web WHERE user_id % 8 = 0", con)
    od = pd.read_sql("SELECT * FROM ordenes_compra WHERE user_id % 8 = 0", con)
    con.close()
    calidad = {"usuarios": len(us), "dup_usuarios": int(us.duplicated("user_id").sum()),
               "edad": conteo_sucios(us["edad"]), "canal_nulo": int(us["canal_adquisicion"].isna().sum()),
               "variantes_canal": int(us["canal_adquisicion"].nunique()),
               "sesiones": len(se), "dup_sesiones": int(se.duplicated("session_id").sum()),
               "duracion": conteo_sucios(se["duracion_seg"]), "paginas": conteo_sucios(se["paginas_vistas"]),
               "ordenes": len(od), "dup_ordenes": int(od.duplicated("order_id").sum()),
               "total_pagado": conteo_sucios(od["total_pagado"]),
               "calificacion_nula": int(od["calificacion_estrellas"].isna().sum())}
    print(calidad)
    us = us.drop_duplicates("user_id").copy()
    se = se.drop_duplicates("session_id").copy()
    od = od.drop_duplicates("order_id").copy()

    us["edad"] = limpiar_num(us["edad"], 16, 100)
    us["edad"] = us["edad"].fillna(us["edad"].median())
    us["canal"] = texto_norm(us["canal_adquisicion"])
    us["canal"] = us["canal"].replace({"organico": "Organico", "paid_search": "Paid_Search", "social_ads": "Social_Ads",
                                       "email": "Email", "referido": "Referido", "desconocido": "Desconocido"})
    se["duracion_seg"] = limpiar_num(se["duracion_seg"], 0, 7200)
    se["paginas_vistas"] = limpiar_num(se["paginas_vistas"], 1, 200)
    se["rebote"] = pd.to_numeric(se["rebote"], errors="coerce")
    od["total_pagado"] = limpiar_num(od["total_pagado"], 0.01)
    od["calificacion_estrellas"] = limpiar_num(od["calificacion_estrellas"], 1, 5)
    od["dias_envio"] = limpiar_num(od["dias_envio"], 0, 60)

    ags = se.groupby("user_id").agg(tasa_rebote=("rebote", "mean"), duracion_promedio_sesion=("duracion_seg", "mean"),
                                    paginas_promedio=("paginas_vistas", "mean"), n_sesiones=("session_id", "count"))
    ago = od.groupby("user_id").agg(dias_envio=("dias_envio", "mean"), tasa_devoluciones=("devuelto", "mean"),
                                    total_gastado=("total_pagado", "sum"), ticket_promedio=("total_pagado", "mean"),
                                    calificacion_prom=("calificacion_estrellas", "mean"), n_ordenes=("order_id", "count"))
    df = us.merge(ags, on="user_id", how="left").merge(ago, on="user_id", how="left")
    for c in ["n_sesiones", "n_ordenes", "total_gastado"]:
        df[c] = df[c].fillna(0)
    for c in ["tasa_rebote", "duracion_promedio_sesion", "paginas_promedio", "dias_envio", "tasa_devoluciones",
              "ticket_promedio", "calificacion_prom"]:
        df[c] = df[c].fillna(df[c].median())
    df["suscripcion_prime"] = df["suscripcion_prime"].fillna(0)
    calidad["filas_final"] = len(df)
    num = ["edad", "tasa_rebote", "duracion_promedio_sesion", "paginas_promedio", "dias_envio", "tasa_devoluciones",
           "total_gastado", "ticket_promedio", "calificacion_prom"]
    limpio = df[num].copy()
    df = agregar_ruido(df, num)
    df["tasa_rebote"] = df["tasa_rebote"].clip(0, 1)
    df["tasa_devoluciones"] = df["tasa_devoluciones"].clip(0, 1)
    for c in ["edad", "duracion_promedio_sesion", "paginas_promedio", "dias_envio", "total_gastado", "ticket_promedio"]:
        df[c] = df[c].clip(lower=0)
    df["calificacion_prom"] = df["calificacion_prom"].clip(1, 5)
    RESULTADOS["churn_calidad"] = calidad
    return df, limpio, num


def macro_f1(y, p):
    return float(f1_score(y, p, average="macro"))


def correr_churn(ruta):
    t0 = time.time()
    df, limpio, num_ruido = etl_churn(ruta)
    titulo("FASE 2 - Caracterizacion de variables (churn)")
    cont = df["riesgo_abandono"].value_counts().sort_index()
    print(cont)
    RESULTADOS["churn_clases"] = cont.to_dict()
    vars_clave = ["tasa_rebote", "duracion_promedio_sesion", "dias_envio", "tasa_devoluciones", "paginas_promedio",
                  "n_sesiones", "n_ordenes", "total_gastado", "ticket_promedio", "calificacion_prom", "edad"]
    medias = df.groupby("riesgo_abandono")[vars_clave].mean().round(3)
    print(medias.T)
    RESULTADOS["churn_medias"] = medias.T.to_dict("index")

    fig, ax = plt.subplots(1, 3, figsize=(14, 3.8))
    cont.plot.bar(ax=ax[0], color=["tab:green", "tab:orange", "tab:red"])
    ax[0].set(title="Clases de riesgo de abandono", xlabel="riesgo (0 bajo, 1 medio, 2 alto)", ylabel="usuarios")
    df.boxplot(column="tasa_rebote", by="riesgo_abandono", ax=ax[1])
    ax[1].set(title="Tasa de rebote por clase", xlabel="riesgo", ylabel="tasa_rebote")
    df.boxplot(column="duracion_promedio_sesion", by="riesgo_abandono", ax=ax[2])
    ax[2].set(title="Duracion prom. de sesion por clase", xlabel="riesgo", ylabel="segundos")
    plt.suptitle("")
    mostrar("churn_distribucion_clases_navegacion")

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    df.boxplot(column="dias_envio", by="riesgo_abandono", ax=ax[0])
    ax[0].set(title="Dias de envio por clase", xlabel="riesgo")
    df.boxplot(column="tasa_devoluciones", by="riesgo_abandono", ax=ax[1])
    ax[1].set(title="Tasa de devoluciones por clase", xlabel="riesgo")
    plt.suptitle("")
    mostrar("churn_logistica_envio_devoluciones")

    titulo("FASE 3 - Entrenamiento (churn)")
    num = ["edad", "suscripcion_prime", "tasa_rebote", "duracion_promedio_sesion", "paginas_promedio", "n_sesiones",
           "dias_envio", "tasa_devoluciones", "total_gastado", "ticket_promedio", "calificacion_prom", "n_ordenes"]
    X = nombre_dummies(df[num + ["canal"]], ["canal"])
    y = df["riesgo_abandono"].astype(int).values
    canal = df["canal"].values
    idx = np.arange(len(X))
    i_tr, i_tmp = train_test_split(idx, test_size=0.4, stratify=y, random_state=SEMILLA)
    i_va, i_te = train_test_split(i_tmp, test_size=0.5, stratify=y[i_tmp], random_state=SEMILLA)
    esc = StandardScaler().fit(X.iloc[i_tr])
    Xs = esc.transform(X)
    RESULTADOS["churn_split"] = [len(i_tr), len(i_va), len(i_te), X.shape[1]]

    print("[Regresion Logistica]")
    lr, est = entrenar_logistica(Xs[i_tr], y[i_tr], Xs[i_va], y[i_va])
    print(est)
    print("[XGBoost]")
    xgb, h_x, mx = entrenar_xgb(X.iloc[i_tr], y[i_tr], X.iloc[i_va], y[i_va])
    print("mejor iteracion:", mx)
    print("[Red neuronal]")
    nn, h_n, mn = entrenar_nn(Xs[i_tr], y[i_tr], Xs[i_va], y[i_va], EPOCAS_CHURN)
    ep_min, ep_sob = epoca_sobreajuste(h_n)
    preds = {"Regresion Logistica": lr.predict(Xs[i_te]), "XGBoost": xgb.predict(X.iloc[i_te]),
             "Red Neuronal": nn.predict(Xs[i_te])}
    yt = y[i_te]
    res = {}
    for nom, p in preds.items():
        res[nom] = {"macro_f1": macro_f1(yt, p), "accuracy": float(accuracy_score(yt, p)),
                    "f1_por_clase": f1_score(yt, p, average=None).tolist(),
                    "recall_por_clase": recall_score(yt, p, average=None).tolist(),
                    "precision_por_clase": precision_score(yt, p, average=None).tolist(),
                    "matriz": confusion_matrix(yt, p).tolist()}
        print(nom, {k: v for k, v in res[nom].items() if k != "matriz"})
    RESULTADOS["churn_modelos"] = res
    RESULTADOS["churn_lr_convergencia"] = est
    RESULTADOS["churn_xgb_mejor_iter"] = mx
    RESULTADOS["churn_nn"] = {"mejor_epoca": ep_min, "epoca_sobreajuste": ep_sob, "historial": h_n}
    curva_aprendizaje(h_n, h_x, mn, mx, "churn_curvas_aprendizaje", ep_sob if ep_sob != ep_min else None)
    ablacion_ruido(X, limpio, num_ruido, i_tr, i_va, i_te, y, "churn_ablacion_ruido")

    fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
    for a, (nom, p) in zip(ax, preds.items()):
        cm = confusion_matrix(yt, p)
        a.imshow(cm, cmap="Blues")
        for i in range(3):
            for j in range(3):
                a.text(j, i, cm[i, j], ha="center", va="center", color="black", fontsize=9)
        a.set(title=f"{nom}\nMacro F1={macro_f1(yt, p):.3f}", xlabel="Predicho", ylabel="Real",
              xticks=[0, 1, 2], yticks=[0, 1, 2])
        a.grid(False)
    mostrar("churn_matrices_confusion")

    # ---- B1: variables que discriminan Riesgo Medio (clase 1)
    cols = X.columns.tolist()
    auc_1vs0, auc_1vs2, auc_1vsR = {}, {}, {}
    for c in cols:
        v = X[c].values
        m02 = np.isin(y, [0, 1])
        m12 = np.isin(y, [1, 2])
        a_0 = roc_auc_score(y[m02] == 1, v[m02])
        a_2 = roc_auc_score(y[m12] == 1, v[m12])
        a_r = roc_auc_score(y == 1, v)
        auc_1vs0[c], auc_1vs2[c], auc_1vsR[c] = a_0, a_2, a_r
    sep = pd.DataFrame({"AUC_1vs0": auc_1vs0, "AUC_1vs2": auc_1vs2, "AUC_1vsResto": auc_1vsR})
    sep["fuerza"] = ((sep["AUC_1vs0"] - 0.5).abs() + (sep["AUC_1vs2"] - 0.5).abs()) / 2
    sep = sep.sort_values("fuerza", ascending=False)
    imp = pd.Series(xgb.feature_importances_, index=cols).sort_values(ascending=False)
    print(sep.round(3).head(10))
    print(imp.head(10))
    RESULTADOS["churn_separacion"] = sep.round(4).head(12).to_dict("index")
    RESULTADOS["churn_importancia_xgb"] = imp.head(10).round(4).to_dict()
    fig, ax = plt.subplots(1, 2, figsize=(13, 4))
    top = sep.head(10)[["AUC_1vs0", "AUC_1vs2"]]
    top.plot.barh(ax=ax[0])
    ax[0].axvline(0.5, color="k", lw=1)
    ax[0].set(title="AUC univariado: Riesgo Medio vs bajo / vs alto", xlabel="AUC (0.5 = no discrimina)")
    imp.head(10).sort_values().plot.barh(ax=ax[1], color="tab:green")
    ax[1].set(title="Importancia XGBoost (ganancia)", xlabel="importancia")
    mostrar("churn_variables_discriminantes_riesgo_medio")

    # ---- B2: PCA 5 componentes
    pca = PCA(n_components=min(10, Xs.shape[1]), random_state=SEMILLA).fit(Xs[i_tr])
    var = pca.explained_variance_ratio_
    print("Varianza explicada:", var.round(4), " acumulada 5 PC:", var[:5].sum())
    P5 = PCA(n_components=5, random_state=SEMILLA).fit(Xs[i_tr])
    Z = P5.transform(Xs)
    lr5, _ = entrenar_logistica(Z[i_tr], y[i_tr], Z[i_va], y[i_va])
    xgb5, _, mx5 = entrenar_xgb(pd.DataFrame(Z[i_tr]), y[i_tr], pd.DataFrame(Z[i_va]), y[i_va])
    f_lr5 = macro_f1(yt, lr5.predict(Z[i_te]))
    f_xgb5 = macro_f1(yt, xgb5.predict(pd.DataFrame(Z[i_te])))
    RESULTADOS["churn_pca"] = {"varianza": var.tolist(), "acum5": float(var[:5].sum()),
                               "f1_lr_5pc": f_lr5, "f1_xgb_5pc": f_xgb5,
                               "f1_lr_full": res["Regresion Logistica"]["macro_f1"],
                               "f1_xgb_full": res["XGBoost"]["macro_f1"],
                               "xgb_5pc_iter": mx5}
    print(RESULTADOS["churn_pca"])
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    ax[0].bar(range(1, len(var) + 1), var * 100)
    ax[0].plot(range(1, len(var) + 1), np.cumsum(var) * 100, "r-o")
    ax[0].axvline(5, color="gray", ls="--")
    ax[0].set(title="Varianza explicada por componente", xlabel="Componente", ylabel="% varianza (barra) / acumulada (linea)")
    w = 0.35
    nombres = ["Reg. Logistica", "XGBoost"]
    full = [res["Regresion Logistica"]["macro_f1"], res["XGBoost"]["macro_f1"]]
    r5 = [f_lr5, f_xgb5]
    ax[1].bar(np.arange(2) - w / 2, full, w, label="Todas las variables")
    ax[1].bar(np.arange(2) + w / 2, r5, w, label="Solo 5 PC")
    ax[1].set_xticks(range(2))
    ax[1].set_xticklabels(nombres)
    ax[1].set(title="Macro F1: variables originales vs 5 PC", ylabel="Macro F1")
    ax[1].legend()
    mostrar("churn_pca_varianza_macrof1")

    # ---- B3: falsos negativos de abandono alto (clase 2) por canal
    mejor = max(res, key=lambda k: res[k]["macro_f1"])
    pm = preds[mejor]
    d = pd.DataFrame({"canal": canal[i_te], "y": yt, "p": pm})
    d2 = d[d["y"] == 2]
    fn = d2.groupby("canal").apply(lambda g: pd.Series({"n_alto": len(g), "fn": int((g["p"] != 2).sum()),
                                                        "tasa_fn": float((g["p"] != 2).mean())}))
    print(mejor, "\n", fn)
    RESULTADOS["churn_fn_canal"] = {"modelo": mejor, "tabla": fn.round(4).to_dict("index")}
    fn_lr = pd.DataFrame({"canal": canal[i_te], "y": yt, "p": preds["Regresion Logistica"]})
    fn_lr = fn_lr[fn_lr["y"] == 2].groupby("canal")["p"].apply(lambda s: float((s != 2).mean()))
    RESULTADOS["churn_fn_canal_lr"] = fn_lr.round(4).to_dict()
    fig, ax = plt.subplots(figsize=(8, 4))
    fn["tasa_fn"].mul(100).sort_values().plot.barh(ax=ax, color="tab:red")
    ax.set(title=f"Falsos negativos de abandono ALTO por canal ({mejor})", xlabel="% de usuarios de riesgo alto no detectados")
    mostrar("churn_falsos_negativos_canal")
    RESULTADOS["churn_tiempo_s"] = time.time() - t0


# ==================================================================================
#                   C)  ESTABILIDAD DE RED ELECTRICA  (smart_grid_energy.db)
# ==================================================================================
ZONAS_INDUSTRIALES = ["Norte_Industrial", "Bajio_Manufactura"]


def etl_red(ruta):
    titulo("FASE 1 (ETL) - smart_grid_energy.db")
    con = sqlite3.connect(ruta)
    lec = pd.read_sql("SELECT * FROM lecturas_medidores WHERE lectura_id % 15 = 0", con)
    sub = pd.read_sql("SELECT * FROM subestaciones", con)
    cl = pd.read_sql("SELECT * FROM telemetria_clima", con)
    con.close()
    calidad = {"lecturas": len(lec), "dup_lecturas": int(lec.duplicated("lectura_id").sum()),
               "voltaje": conteo_sucios(lec["voltaje_v"]), "corriente": conteo_sucios(lec["corriente_a"]),
               "factor_potencia": conteo_sucios(lec["factor_potencia"]), "zona_nula": int(lec["zona"].isna().sum()),
               "variantes_zona": int(lec["zona"].nunique()),
               "clima_filas": len(cl), "temperatura": conteo_sucios(cl["temperatura_c"]),
               "humedad_nula": int(cl["humedad_pct"].isna().sum())}
    print(calidad)
    lec = lec.drop_duplicates("lectura_id").copy()
    lec["voltaje_v"] = limpiar_num(lec["voltaje_v"], 150, 300)
    lec["corriente_a"] = limpiar_num(lec["corriente_a"], 0.01, 300)
    lec["factor_potencia"] = limpiar_num(lec["factor_potencia"], 0.3, 1.0)
    # zona: se toma de la tabla maestra de subestaciones (corrige nulos y variantes de texto)
    lec = lec.merge(sub, on="substation_id", how="left", suffixes=("_lec", ""))
    lec["zona"] = lec["zona"].fillna("Desconocida")

    cl = cl.drop_duplicates("clima_id").copy()
    cl["zona"] = cl["zona"].astype("string").str.strip().str.lower()
    mapa = {z.lower(): z for z in sub["zona"].unique()}
    cl["zona"] = cl["zona"].map(mapa)
    cl["temperatura_c"] = limpiar_num(cl["temperatura_c"], -20, 60)
    cl["humedad_pct"] = limpiar_num(cl["humedad_pct"], 0, 100)
    cl["velocidad_viento"] = limpiar_num(cl["velocidad_viento"], 0, 150)
    cl = cl.dropna(subset=["zona"])
    cl_agg = cl.groupby(["zona", "hora_idx"]).agg(temperatura_c=("temperatura_c", "mean"), humedad_pct=("humedad_pct", "mean"),
                                                   velocidad_viento=("velocidad_viento", "mean")).reset_index()
    df = lec.merge(cl_agg, on=["zona", "hora_idx"], how="left")
    for c in ["voltaje_v", "corriente_a", "factor_potencia", "temperatura_c", "humedad_pct", "velocidad_viento"]:
        df[c] = df.groupby("zona")[c].transform(lambda s: s.fillna(s.median()))
        df[c] = df[c].fillna(df[c].median())
    df["hora_dia"] = df["hora_idx"] % 24
    df["antiguedad"] = 2025 - df["anio_instalacion"]
    df["pre2005"] = (df["anio_instalacion"] < 2005).astype(int)

    # --- etiqueta: 0 nominal, 1 elevada (>= P75 de consumo), 2 sobrecarga critica (>= P95)
    q75, q95 = df["consumo_kwh"].quantile([0.75, 0.95])
    df["clase"] = 0
    df.loc[df["consumo_kwh"] >= q75, "clase"] = 1
    df.loc[df["consumo_kwh"] >= q95, "clase"] = 2
    calidad.update({"filas_final": len(df), "umbral_elevada_kwh": float(q75), "umbral_critica_kwh": float(q95)})

    num = ["voltaje_v", "corriente_a", "factor_potencia", "temperatura_c", "humedad_pct", "velocidad_viento"]
    limpio = df[num].copy()
    df = agregar_ruido(df, num)
    df["factor_potencia"] = df["factor_potencia"].clip(0, 1)
    df["humedad_pct"] = df["humedad_pct"].clip(0, 100)
    df["velocidad_viento"] = df["velocidad_viento"].clip(lower=0)
    df["corriente_a"] = df["corriente_a"].clip(lower=0)
    RESULTADOS["red_calidad"] = calidad
    return df, limpio, num


def correr_red(ruta):
    t0 = time.time()
    df, limpio, num_ruido = etl_red(ruta)
    titulo("FASE 2 - Caracterizacion de variables (red electrica)")
    cont = df["clase"].value_counts().sort_index()
    print(cont)
    RESULTADOS["red_clases"] = cont.to_dict()
    cols_f = ["voltaje_v", "corriente_a", "factor_potencia", "temperatura_c", "humedad_pct", "velocidad_viento"]
    medias = df.groupby("clase")[cols_f + ["capacidad_mw", "antiguedad"]].mean().round(3)
    print(medias.T)
    RESULTADOS["red_medias"] = medias.T.to_dict("index")
    desc = df[cols_f + ["consumo_kwh"]].describe().T[["mean", "std", "min", "50%", "max"]]
    RESULTADOS["red_descriptivo"] = desc.round(3).to_dict("index")

    fig, ax = plt.subplots(1, 3, figsize=(14, 3.8))
    df["consumo_kwh"].hist(bins=70, ax=ax[0], color="tab:blue")
    ax[0].axvline(RESULTADOS["red_calidad"]["umbral_elevada_kwh"], color="orange", ls="--", label="P75 (elevada)")
    ax[0].axvline(RESULTADOS["red_calidad"]["umbral_critica_kwh"], color="red", ls="--", label="P95 (critica)")
    ax[0].set(title="Consumo (kWh) y umbrales de clase", xlabel="kWh")
    ax[0].legend(fontsize=8)
    cont.plot.bar(ax=ax[1], color=["tab:green", "tab:orange", "tab:red"])
    ax[1].set(title="Clases (0 nominal, 1 elevada, 2 critica)", xlabel="clase", ylabel="lecturas")
    df.groupby("zona")["clase"].apply(lambda s: (s == 2).mean() * 100).sort_values().plot.barh(ax=ax[2], color="tab:red")
    ax[2].set(title="Sobrecarga critica (%) por zona", xlabel="% de lecturas")
    mostrar("red_distribucion_clases_zona")

    fig, ax = plt.subplots(2, 3, figsize=(14, 6))
    for a, c in zip(ax.ravel(), cols_f):
        df.boxplot(column=c, by="clase", ax=a)
        a.set(title=c, xlabel="clase")
    plt.suptitle("Variables fisicas por clase de carga")
    mostrar("red_variables_fisicas_por_clase")

    titulo("FASE 3 - Entrenamiento (red electrica)")
    feats = cols_f + ["hora_dia", "capacidad_mw", "antiguedad"]
    X = nombre_dummies(df[feats + ["zona"]], ["zona"])
    y = df["clase"].astype(int).values
    meta = df[["zona", "pre2005", "temperatura_c", "anio_instalacion"]].copy()
    idx = np.arange(len(X))
    i_tr, i_tmp = train_test_split(idx, test_size=0.4, stratify=y, random_state=SEMILLA)
    i_va, i_te = train_test_split(i_tmp, test_size=0.5, stratify=y[i_tmp], random_state=SEMILLA)
    esc = StandardScaler().fit(X.iloc[i_tr])
    Xs = esc.transform(X)
    RESULTADOS["red_split"] = [len(i_tr), len(i_va), len(i_te), X.shape[1]]
    print("[Regresion Logistica]")
    lr, est = entrenar_logistica(Xs[i_tr], y[i_tr], Xs[i_va], y[i_va])
    print(est)
    print("[XGBoost]")
    xgb, h_x, mx = entrenar_xgb(X.iloc[i_tr], y[i_tr], X.iloc[i_va], y[i_va])
    print("mejor iteracion:", mx)
    print("[Red neuronal - 120 epocas]")
    nn, h_n, mn = entrenar_nn(Xs[i_tr], y[i_tr], Xs[i_va], y[i_va], EPOCAS_RED)
    ep_min, ep_sob = epoca_sobreajuste(h_n)
    yt = y[i_te]
    preds = {"Regresion Logistica": lr.predict(Xs[i_te]), "XGBoost": xgb.predict(X.iloc[i_te]),
             "Red Neuronal": nn.predict(Xs[i_te])}
    res = {}
    for nom, p in preds.items():
        res[nom] = {"macro_f1": macro_f1(yt, p), "accuracy": float(accuracy_score(yt, p)),
                    "recall_por_clase": recall_score(yt, p, average=None).tolist(),
                    "precision_por_clase": precision_score(yt, p, average=None).tolist(),
                    "f1_por_clase": f1_score(yt, p, average=None).tolist(),
                    "matriz": confusion_matrix(yt, p).tolist()}
        print(nom, {k: v for k, v in res[nom].items() if k != "matriz"})
    RESULTADOS["red_modelos"] = res
    RESULTADOS["red_lr_convergencia"] = est
    RESULTADOS["red_xgb_mejor_iter"] = mx
    RESULTADOS["red_nn"] = {"mejor_epoca": ep_min, "epoca_sobreajuste": ep_sob,
                            "val_loss_min": min(h_n["val_loss"]), "historial": h_n}
    curva_aprendizaje(h_n, h_x, mn, mx, "red_curvas_aprendizaje", ep_sob if ep_sob != ep_min else None)
    ablacion_ruido(X, limpio, num_ruido, i_tr, i_va, i_te, y, "red_ablacion_ruido")

    fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
    for a, (nom, p) in zip(ax, preds.items()):
        cm = confusion_matrix(yt, p)
        a.imshow(cm, cmap="Blues")
        for i in range(3):
            for j in range(3):
                a.text(j, i, cm[i, j], ha="center", va="center", fontsize=9)
        a.set(title=f"{nom}\nMacro F1={macro_f1(yt, p):.3f}", xlabel="Predicho", ylabel="Real",
              xticks=[0, 1, 2], yticks=[0, 1, 2])
        a.grid(False)
    mostrar("red_matrices_confusion")

    # ---- C1: sobrecarga critica con temperatura > 30 C en zonas industriales
    mt = meta.iloc[i_te].reset_index(drop=True)
    pnn = preds["Red Neuronal"]
    filtro = (mt["temperatura_c"] > 30) & (mt["zona"].isin(ZONAS_INDUSTRIALES))
    def metr(mask, p):
        yy, pp = yt[mask.values], p[mask.values]
        n2 = int((yy == 2).sum())
        if n2 == 0:
            return {"n": int(mask.sum()), "n_critica": 0}
        return {"n": int(mask.sum()), "n_critica": n2, "recall": float(((pp == 2) & (yy == 2)).sum() / n2),
                "precision": float(((pp == 2) & (yy == 2)).sum() / max((pp == 2).sum(), 1)),
                "f1": float(f1_score(yy == 2, pp == 2))}
    c1 = {nom: metr(filtro, p) for nom, p in preds.items()}
    c1_todas = {nom: metr(mt["temperatura_c"] > 30, p) for nom, p in preds.items()}
    c1_global = {nom: metr(pd.Series(np.ones(len(yt), dtype=bool)), p) for nom, p in preds.items()}
    c1_frio = {nom: metr(~(mt["temperatura_c"] > 30), p) for nom, p in preds.items()}
    RESULTADOS["red_c1"] = {"industrial_gt30": c1, "todas_gt30": c1_todas, "global": c1_global, "resto_temp": c1_frio}
    print("C1 industrial >30C:", c1)

    fig, ax = plt.subplots(figsize=(7.5, 4))
    etiquetas = ["Global", "Temp <= 30C", "Temp > 30C (todas)", "Industrial y > 30C"]
    grupos = [c1_global, c1_frio, c1_todas, c1]
    w = 0.25
    for k, nom in enumerate(preds):
        vals = [g[nom].get("recall", 0) for g in grupos]
        ax.bar(np.arange(4) + (k - 1) * w, vals, w, label=nom)
    ax.set_xticks(range(4))
    ax.set_xticklabels(etiquetas, fontsize=8)
    ax.set(title="Recall de Sobrecarga Critica (clase 2)", ylabel="Recall", ylim=(0, 1))
    ax.legend(fontsize=8)
    mostrar("red_recall_sobrecarga_temperatura")

    # ---- C2: PCA sobre voltaje, corriente, factor_potencia y temperatura
    var4 = ["voltaje_v", "corriente_a", "factor_potencia", "temperatura_c"]
    Z4 = StandardScaler().fit_transform(df[var4])
    pca = PCA(n_components=4, random_state=SEMILLA).fit(Z4)
    carg = pd.DataFrame(pca.components_.T, index=var4, columns=[f"PC{i + 1}" for i in range(4)])
    sc = pca.transform(Z4)
    m01 = df["clase"].values < 2
    aucs = {f"PC{i + 1}": float(roc_auc_score(df["clase"].values >= 1, sc[:, i])) for i in range(4)}
    corr_pc = {f"PC{i + 1}": float(np.corrcoef(sc[:, i], df["consumo_kwh"].values)[0, 1]) for i in range(4)}
    print(carg.round(3), "\nvarianza:", pca.explained_variance_ratio_, "\nAUC nominal vs elevada+:", aucs)
    RESULTADOS["red_pca"] = {"varianza": pca.explained_variance_ratio_.tolist(), "cargas": carg.round(4).to_dict("index"),
                             "auc_pc": aucs, "corr_consumo": corr_pc}
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    carg[["PC1", "PC2"]].plot.bar(ax=ax[0])
    ax[0].set(title="Cargas (loadings) de PC1 y PC2", ylabel="carga")
    ax[0].tick_params(axis="x", rotation=20)
    ax[1].bar(range(1, 5), pca.explained_variance_ratio_ * 100)
    ax[1].set(title="Varianza explicada (%)", xlabel="Componente")
    s = rng.choice(len(sc), 6000, replace=False)
    cols_c = np.array(["tab:green", "tab:orange", "tab:red"])
    ax[2].scatter(sc[s, 0], sc[s, 1], c=cols_c[df["clase"].values[s]], s=5, alpha=.5)
    ax[2].set(title="Espacio PC1-PC2 (verde nominal, naranja elevada, rojo critica)", xlabel="PC1", ylabel="PC2")
    mostrar("red_pca_cargas_fisicas")

    # ---- C3: subestaciones anteriores a 2005
    dd = pd.DataFrame({"pre2005": mt["pre2005"].values, "y": yt})
    tabla = {}
    for nom, p in preds.items():
        dd["err"] = (p != yt)
        e = dd.groupby("pre2005")["err"].agg(["mean", "size"])
        tabla[nom] = {"error_pre2005": float(e.loc[1, "mean"]), "error_moderna": float(e.loc[0, "mean"]),
                      "n_pre": int(e.loc[1, "size"]), "n_mod": int(e.loc[0, "size"])}
        # error solo en clase critica (fallo en detectar)
        m2 = dd["y"] == 2
        tabla[nom]["fn_critica_pre"] = float((p[(dd["pre2005"] == 1) & m2] != 2).mean())
        tabla[nom]["fn_critica_mod"] = float((p[(dd["pre2005"] == 0) & m2] != 2).mean())
    freq = df.groupby("pre2005")["clase"].apply(lambda s: (s == 2).mean())
    ct = pd.crosstab(df["pre2005"], df["clase"] == 2)
    chi2, pval, _, _ = chi2_contingency(ct)
    ct_err = pd.crosstab(dd["pre2005"], dd["err"])
    chi_e, p_e, _, _ = chi2_contingency(ct_err)
    RESULTADOS["red_c3"] = {"tabla": tabla, "freq_critica_pre": float(freq.loc[1]), "freq_critica_mod": float(freq.loc[0]),
                            "chi2_frecuencia": float(chi2), "p_frecuencia": float(pval),
                            "chi2_error_nn": float(chi_e), "p_error_nn": float(p_e),
                            "n_subest_pre": int(df.loc[df.pre2005 == 1, "substation_id"].nunique()),
                            "n_subest_mod": int(df.loc[df.pre2005 == 0, "substation_id"].nunique())}
    print(RESULTADOS["red_c3"])
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    pd.DataFrame({n: [t["error_pre2005"] * 100, t["error_moderna"] * 100] for n, t in tabla.items()},
                 index=["Antes de 2005", "2005 o despues"]).plot.bar(ax=ax[0])
    ax[0].set(title="Tasa de error de clasificacion (%)", ylabel="% error")
    ax[0].tick_params(axis="x", rotation=0)
    (freq * 100).rename({1: "Antes de 2005", 0: "2005 o despues"}).plot.bar(ax=ax[1], color=["tab:green", "tab:red"])
    ax[1].set(title="Frecuencia de Sobrecarga Critica (%)", ylabel="% de lecturas")
    ax[1].tick_params(axis="x", rotation=0)
    mostrar("red_vulnerabilidad_infraestructura")
    RESULTADOS["red_tiempo_s"] = time.time() - t0


# ----------------------------------------------------------------------------------
# PROGRAMA PRINCIPAL
# ----------------------------------------------------------------------------------
def identificar(rutas):
    d = {}
    for r in rutas:
        n = os.path.basename(r).lower()
        if "fraud" in n:
            d["fraude"] = r
        elif "churn" in n or "ecommerce" in n:
            d["churn"] = r
        elif "grid" in n or "energy" in n:
            d["red"] = r
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--solo", choices=["fraude", "churn", "red"], default=None)
    ap.add_argument("--carpeta", default=None, help="carpeta donde buscar las bases .db")
    args = ap.parse_args()
    # 1) busqueda automatica
    bases = buscar_archivos(args.carpeta)
    necesarias = [args.solo] if args.solo else list(BASES)
    faltan = [k for k in necesarias if k not in bases]
    # 2) si falta alguna, se abre el selector (seleccion multiple)
    if faltan:
        print("No se encontraron automaticamente:", [BASES[k] for k in faltan])
        bases.update(identificar(seleccionar_archivos()))
    print("Bases detectadas:", bases)
    orden = [("fraude", correr_fraude), ("churn", correr_churn), ("red", correr_red)]
    for clave, fn in orden:
        if args.solo and args.solo != clave:
            continue
        if clave in bases:
            fn(bases[clave])
        else:
            print(f"[aviso] No se selecciono la base de datos de '{clave}'.")
    titulo("FIN DEL PROCESO")


if __name__ == "__main__":
    main()