
import io
import warnings
from datetime import datetime

import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.stattools import adfuller
from statsmodels.graphics.tsaplots import plot_acf
from statsmodels.stats.diagnostic import acorr_ljungbox
from scipy import stats
import matplotlib.pyplot as plt
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, PageBreak
from reportlab.lib.units import cm

st.set_page_config(page_title="TimeLab | ARMA vs ARIMA", page_icon="📈", layout="wide")

# ---------- Estilo ----------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Manrope:wght@500;600;700;800&display=swap');
html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
.stApp { background: #F4F6FA; color: #243047; }
[data-testid="stSidebar"] { background: #EEF0F7; border-right: 1px solid #E0E4EF; }
[data-testid="stSidebar"] * { color: #27344B; }
h1,h2,h3 { font-family: 'Manrope', sans-serif !important; color: #17365D; }
.hero { background: linear-gradient(115deg,#17365D 0%,#354F78 58%,#806B9F 100%);
        border-radius: 20px; padding: 25px 30px; color: white; margin-bottom: 18px; }
.hero h1 { color:white !important; font-size: 29px; margin:0; }
.hero p { color:#E9EAF5; margin:7px 0 0 0; font-size:14px; }
.eyebrow { text-transform:uppercase; letter-spacing:2px; font-size:10px; font-weight:800; color:#F6B7CA; }
.kpi { background:white; border:1px solid #E6E9F1; border-radius:16px; padding:16px 18px; min-height:112px;
       box-shadow:0 3px 12px rgba(23,54,93,.04); }
.kpi-label { color:#78839A; font-size:11px; text-transform:uppercase; letter-spacing:1px; font-weight:700; }
.kpi-value { color:#17365D; font-size:26px; font-weight:800; margin-top:6px; }
.kpi-note { color:#929BAE; font-size:11px; margin-top:2px; }
.section-card { background:white; border:1px solid #E7EAF2; border-radius:17px; padding:18px 20px; }
.interpret { background:#FFF0F4; border-left:4px solid #E98BA8; border-radius:9px; padding:11px 14px;
             color:#603B4B; font-size:13px; margin:7px 0 15px 0; }
.info { background:#F0EDFA; border-left:4px solid #9C8AC7; border-radius:9px; padding:11px 14px; color:#51466F; font-size:13px; }
.warning { background:#FFF3E9; border-left:4px solid #F29A70; border-radius:9px; padding:11px 14px; color:#70432F; font-size:13px; }
div[data-testid="stMetric"] { background:white; border:1px solid #E6E9F1; padding:12px 15px; border-radius:14px; }
.stButton button, .stDownloadButton button { border-radius:11px; font-weight:700; }
.stTabs [data-baseweb="tab-list"] { gap:8px; }
.stTabs [data-baseweb="tab"] { background:#ECEEF5; border-radius:10px 10px 0 0; padding:9px 16px; }
.stTabs [aria-selected="true"] { background:#F8DCE6 !important; color:#17365D !important; }
.small-muted { color:#8490A4; font-size:12px; }
</style>
""", unsafe_allow_html=True)

# ---------- Funciones ----------
def simulate_series(n=120, seed=42, pattern="Tendencia con estacionalidad"):
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    noise = rng.normal(0, 7, n)
    if pattern == "Estacionaria":
        vals = 100 + 8*np.sin(2*np.pi*t/12) + noise
    elif pattern == "Tendencia lineal":
        vals = 60 + 0.65*t + noise
    else:
        vals = 60 + 0.45*t + 10*np.sin(2*np.pi*t/12) + noise
    dates = pd.date_range("2016-01-01", periods=n, freq="MS")
    return pd.DataFrame({"fecha": dates, "valor": vals.round(2)})

def prepare_data(df):
    df = df.copy()
    if "valor" not in df.columns:
        raise ValueError("El CSV debe incluir una columna llamada 'valor'.")
    df["valor"] = pd.to_numeric(df["valor"], errors="coerce")
    df = df.dropna(subset=["valor"])
    if "fecha" in df.columns:
        df["fecha"] = pd.to_datetime(df["fecha"], errors="coerce")
        if df["fecha"].notna().all():
            df = df.sort_values("fecha").set_index("fecha")
        else:
            df = df.reset_index(drop=True)
    else:
        df = df.reset_index(drop=True)
    if len(df) < 50:
        raise ValueError(f"Se requieren al menos 50 observaciones. Se recibieron {len(df)}.")
    if df["valor"].nunique() < 2:
        raise ValueError("La serie debe tener variación; todos los valores son iguales.")
    return df

def adf_result(series):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = adfuller(np.asarray(series, dtype=float), autolag="AIC")
    return {"stat": result[0], "p": result[1], "lags": result[2], "nobs": result[3]}

def fit_model(train, order):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = ARIMA(train, order=order, enforce_stationarity=False, enforce_invertibility=False)
        return model.fit()

def rmse(actual, predicted):
    actual, predicted = np.asarray(actual), np.asarray(predicted)
    return float(np.sqrt(np.mean((actual-predicted)**2)))

def forecast_frame(fit, h, index):
    fc = fit.get_forecast(steps=h)
    mean = np.asarray(fc.predicted_mean)
    ci = np.asarray(fc.conf_int(alpha=0.05))
    if isinstance(index, pd.DatetimeIndex) and len(index) > 1:
        freq = pd.infer_freq(index)
        if freq:
            future_idx = pd.date_range(index[-1], periods=h+1, freq=freq)[1:]
        else:
            future_idx = pd.RangeIndex(len(index), len(index)+h)
    else:
        future_idx = pd.RangeIndex(len(index), len(index)+h)
    return pd.DataFrame({"pronostico": mean, "inferior": ci[:,0], "superior": ci[:,1]}, index=future_idx)

def chart_theme(fig, height=390):
    fig.update_layout(height=height, template="plotly_white", paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="white", font=dict(family="DM Sans", color="#536078", size=12),
        margin=dict(l=18,r=18,t=35,b=18), legend=dict(orientation="h", y=1.12, x=0))
    fig.update_xaxes(showgrid=False, linecolor="#E5E9F1")
    fig.update_yaxes(gridcolor="#EEF1F6", zeroline=False)
    return fig

def series_chart(data, forecasts=None, title="Serie y pronóstico"):
    fig = go.Figure()
    x = data.index if isinstance(data.index, pd.DatetimeIndex) else np.arange(len(data))
    fig.add_trace(go.Scatter(x=x, y=data["valor"], name="Serie observada", line=dict(color="#17365D", width=2.2)))
    if forecasts:
        for name, frame, color in forecasts:
            fig.add_trace(go.Scatter(x=frame.index, y=frame["superior"], mode="lines", line=dict(width=0),
                                     showlegend=False, hoverinfo="skip"))
            fig.add_trace(go.Scatter(x=frame.index, y=frame["inferior"], mode="lines", line=dict(width=0),
                                     fill="tonexty", fillcolor="rgba(233,139,168,.16)", name=f"IC 95 % · {name}",
                                     hoverinfo="skip"))
            fig.add_trace(go.Scatter(x=frame.index, y=frame["pronostico"], name=f"Pronóstico {name}",
                                     line=dict(color=color, width=2.5, dash="dash"), mode="lines+markers"))
    fig.update_layout(title=title, yaxis_title="Valor", xaxis_title="Periodo")
    return chart_theme(fig)

def residual_fig(resid):
    fig = make_subplots(rows=1, cols=2, subplot_titles=("Residuos en el tiempo","Distribución de residuos"))
    fig.add_trace(go.Scatter(y=resid, mode="lines", line=dict(color="#8D7AB8", width=1.6), name="Residuo"), row=1,col=1)
    fig.add_hline(y=0, line_dash="dash", line_color="#E98BA8", row=1,col=1)
    fig.add_trace(go.Histogram(x=resid, nbinsx=22, marker_color="#E98BA8", opacity=.8, name="Frecuencia"), row=1,col=2)
    fig.update_xaxes(title_text="Observación", row=1,col=1)
    fig.update_yaxes(title_text="Residuo", row=1,col=1)
    fig.update_xaxes(title_text="Residuo", row=1,col=2)
    fig.update_yaxes(title_text="Frecuencia", row=1,col=2)
    return chart_theme(fig, 350)

def make_pdf(report):
    """Genera un informe gerencial visual con gráficos, tablas y conclusiones."""
    buff = io.BytesIO()
    navy = colors.HexColor("#17365D")
    blue = colors.HexColor("#355B86")
    lilac = colors.HexColor("#8F7AB9")
    coral = colors.HexColor("#E98BA8")
    pale = colors.HexColor("#F1F3F9")
    pale_pink = colors.HexColor("#FFF0F4")
    pale_lilac = colors.HexColor("#F0EDFA")
    ink = colors.HexColor("#344258")
    doc = SimpleDocTemplate(buff, pagesize=A4, rightMargin=1.55*cm, leftMargin=1.55*cm,
                            topMargin=1.75*cm, bottomMargin=1.55*cm)
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name="Cover2", parent=styles["Title"], textColor=navy,
                              alignment=TA_LEFT, fontSize=21, leading=25, spaceAfter=5))
    styles.add(ParagraphStyle(name="Sub2", parent=styles["Normal"], textColor=lilac,
                              fontSize=9, leading=13, spaceAfter=12))
    styles.add(ParagraphStyle(name="H2Blue", parent=styles["Heading2"], textColor=navy,
                              fontSize=13, leading=16, spaceBefore=10, spaceAfter=6))
    styles.add(ParagraphStyle(name="BodySmall2", parent=styles["BodyText"], textColor=ink,
                              fontSize=8.6, leading=12.5, spaceAfter=5))
    styles.add(ParagraphStyle(name="Tiny2", parent=styles["BodyText"], textColor=ink,
                              fontSize=7.3, leading=9.5))
    styles.add(ParagraphStyle(name="Callout2", parent=styles["BodyText"], textColor=navy,
                              fontSize=9, leading=13, leftIndent=5, rightIndent=5, spaceAfter=2))

    def safe(s):
        return str(s).replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')

    def chart_image(kind):
        fig, ax = plt.subplots(figsize=(7.0, 2.55), dpi=170)
        fig.patch.set_facecolor("white")
        ax.set_facecolor("#FBFCFE")
        if kind == "history":
            hist = report["values"]
            x = np.arange(len(hist))
            ax.plot(x, hist, color="#17365D", linewidth=2.2)
            ax.fill_between(x, hist, min(0, float(np.min(hist))), color="#8F7AB9", alpha=.10)
            ax.scatter([x[-1]], [hist[-1]], color="#E98BA8", s=28, zorder=4)
            ax.set_title("Evolución histórica de la variable", color="#17365D", fontsize=10, weight="bold")
        elif kind == "validation":
            actual = report["test_values"]
            ix = np.arange(len(actual))
            ax.plot(ix, actual, color="#17365D", linewidth=2.1, marker="o", markersize=3, label="Real")
            ax.plot(ix, report["arma_test"], color="#E98BA8", linewidth=1.9, label="Pronóstico ARMA")
            ax.plot(ix, report["arima_test"], color="#8F7AB9", linewidth=1.9, label="Pronóstico ARIMA")
            ax.axvspan(-.2, len(actual)-.8, color="#F6E8C9", alpha=.28)
            ax.set_title("Validación: valores reales frente a pronósticos", color="#17365D", fontsize=10, weight="bold")
            ax.legend(frameon=False, ncol=3, fontsize=7, loc="upper left")
        else:
            hist = report["values"]
            fc = report["forecast"]
            xh = np.arange(len(hist))
            xf = np.arange(len(hist), len(hist)+len(fc))
            ax.plot(xh, hist, color="#17365D", linewidth=2.1, label="Serie histórica")
            ax.plot(xf, fc["pronostico"], color="#8F7AB9", linewidth=2.3, marker="o", markersize=2.5, label="Pronóstico")
            ax.fill_between(xf, fc["inferior"], fc["superior"], color="#E98BA8", alpha=.22, label="Intervalo 95 %")
            ax.plot(xf, fc["inferior"], color="#E98BA8", linewidth=.8, alpha=.7)
            ax.plot(xf, fc["superior"], color="#E98BA8", linewidth=.8, alpha=.7)
            ax.set_title("Pronóstico futuro e intervalo de confianza del 95 %", color="#17365D", fontsize=10, weight="bold")
            ax.legend(frameon=False, ncol=3, fontsize=7, loc="upper left")
        ax.grid(axis="y", color="#E8ECF3", linewidth=.7)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color("#D9DFE9")
        ax.tick_params(labelsize=7, colors="#59677D")
        ax.set_xlabel("Períodos", fontsize=7, color="#59677D")
        fig.tight_layout(pad=1.4)
        image_buff = io.BytesIO()
        fig.savefig(image_buff, format="png", bbox_inches="tight", facecolor="white")
        plt.close(fig)
        image_buff.seek(0)
        return Image(image_buff, width=16.8*cm, height=6.1*cm)

    def section(title):
        return Paragraph(title, styles["H2Blue"])

    def make_table(rows, widths, header_color=navy, font=7.5):
        tbl = Table(rows, colWidths=widths, repeatRows=1, hAlign="LEFT")
        tbl.setStyle(TableStyle([
            ("BACKGROUND", (0,0), (-1,0), header_color),
            ("TEXTCOLOR", (0,0), (-1,0), colors.white),
            ("FONTNAME", (0,0), (-1,-1), "Helvetica"),
            ("FONTSIZE", (0,0), (-1,-1), font),
            ("LEADING", (0,0), (-1,-1), font+2),
            ("GRID", (0,0), (-1,-1), .45, colors.HexColor("#DCE2EC")),
            ("ROWBACKGROUNDS", (0,1), (-1,-1), [colors.white, pale]),
            ("VALIGN", (0,0), (-1,-1), "MIDDLE"),
            ("LEFTPADDING", (0,0), (-1,-1), 6),
            ("RIGHTPADDING", (0,0), (-1,-1), 6),
            ("TOPPADDING", (0,0), (-1,-1), 6),
            ("BOTTOMPADDING", (0,0), (-1,-1), 6),
        ]))
        return tbl

    def footer(canvas, document):
        canvas.saveState()
        w, _ = A4
        canvas.setStrokeColor(colors.HexColor("#E3E7EF"))
        canvas.line(1.55*cm, 1.15*cm, w-1.55*cm, 1.15*cm)
        canvas.setFont("Helvetica", 7)
        canvas.setFillColor(colors.HexColor("#7D8799"))
        canvas.drawString(1.55*cm, .78*cm, "TIMELAB · INFORME GERENCIAL ARMA vs. ARIMA")
        canvas.drawRightString(w-1.55*cm, .78*cm, f"Página {document.page}")
        canvas.restoreState()

    vals = report["values"]
    last = float(vals[-1])
    first_recent = float(vals[-min(report["h"]+1, len(vals))])
    trend = ((last-first_recent)/abs(first_recent)*100) if first_recent else 0.0
    fc = report["forecast"]
    final_fc = float(fc["pronostico"].iloc[-1])
    final_low = float(fc["inferior"].iloc[-1])
    final_high = float(fc["superior"].iloc[-1])
    growth = ((final_fc-last)/abs(last)*100) if last else 0.0
    uncertainty = ((final_high-final_low)/abs(final_fc)*100) if final_fc else 0.0
    best_label = report["best"]
    best_model = report[best_label.lower()]
    best_order = report["arma_order"] if best_label == "ARMA" else report["arima_order"]
    variable = safe(report.get("variable", "Variable analizada"))
    unit = safe(report.get("unit", "unidades"))
    generated = datetime.now().strftime("%d/%m/%Y %H:%M")

    story = [
        Table([[Paragraph("TIMELAB  /  LABORATORIO DE ANALÍTICA", ParagraphStyle("eyebrow2", parent=styles["Tiny2"], textColor=colors.white, fontSize=8, leading=10))]],
              colWidths=[17.0*cm], style=TableStyle([("BACKGROUND",(0,0),(-1,-1),navy), ("BOX",(0,0),(-1,-1),0,navy), ("LEFTPADDING",(0,0),(-1,-1),10), ("TOPPADDING",(0,0),(-1,-1),7), ("BOTTOMPADDING",(0,0),(-1,-1),7)])),
        Spacer(1, 10),
        Paragraph(f"Informe gerencial: {variable}", styles["Cover2"]),
        Paragraph(f"Pronóstico a {report['h']} períodos · generado el {generated} · Simulador ARMA vs. ARIMA", styles["Sub2"]),
        section("1. Resumen ejecutivo"),
    ]
    kpi_rows = [[
        Paragraph(f"<font color='#7D8799' size='7'>ÚLTIMO DATO</font><br/><font color='#17365D' size='15'><b>{last:,.2f}</b></font><br/><font size='7'>{unit}</font>", styles["Tiny2"]),
        Paragraph(f"<font color='#7D8799' size='7'>PRONÓSTICO FINAL</font><br/><font color='#8F7AB9' size='15'><b>{final_fc:,.2f}</b></font><br/><font size='7'>{growth:+.1f}% vs. último dato</font>", styles["Tiny2"]),
        Paragraph(f"<font color='#7D8799' size='7'>MODELO SUGERIDO</font><br/><font color='#E07898' size='15'><b>{best_label}</b></font><br/><font size='7'>Orden {best_order}</font>", styles["Tiny2"]),
    ]]
    kt = Table(kpi_rows, colWidths=[5.65*cm]*3)
    kt.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,-1),pale_lilac), ("BOX",(0,0),(-1,-1),.5,colors.HexColor("#E3DDF0")), ("INNERGRID",(0,0),(-1,-1),.5,colors.white), ("VALIGN",(0,0),(-1,-1),"MIDDLE"), ("LEFTPADDING",(0,0),(-1,-1),9), ("TOPPADDING",(0,0),(-1,-1),9), ("BOTTOMPADDING",(0,0),(-1,-1),9)]))
    story += [kt, Spacer(1, 8),
        Paragraph(f"• La variable analizada es <b>{variable}</b>, con {report['n']} observaciones disponibles.<br/>"
                  f"• Variación reciente: <b>{trend:+.1f}%</b> en los últimos períodos considerados.<br/>"
                  f"• Pronóstico final: <b>{final_fc:,.2f} {unit}</b>, con intervalo probable del 95% entre <b>{final_low:,.2f}</b> y <b>{final_high:,.2f}</b>.<br/>"
                  f"• El modelo con menor RMSE de validación es <b>{best_label}{best_order}</b> (RMSE {best_model['rmse']:.3f}).<br/>"
                  f"• Amplitud del intervalo final: aproximadamente <b>{uncertainty:.1f}%</b> del pronóstico.", styles["BodySmall2"]),
        section("2. Situación de la variable"),
        Paragraph(f"La prueba ADF en niveles obtuvo un estadístico de {report['adf_level']['stat']:.4f} y un valor p de {report['adf_level']['p']:.4f}. "
                  f"En primera diferencia, el valor p fue {report['adf_diff']['p']:.4f}. Con un nivel de significancia del 5%, "
                  f"{'se encuentra evidencia de estacionariedad en niveles' if report['adf_level']['p'] < .05 else 'no se encuentra evidencia suficiente de estacionariedad en niveles'}. "
                  f"La interpretación debe complementarse con el comportamiento visual y el contexto de la variable.", styles["BodySmall2"]),
        chart_image("history"),
        section("3. Qué modelo usar y por qué"),
    ]
    rows = [["Modelo", "Orden", "RMSE validación", "AIC", "BIC", "Ljung-Box p"],
            ["ARMA", str(report["arma_order"]), f"{report['arma']['rmse']:.3f}", f"{report['arma']['aic']:.2f}", f"{report['arma']['bic']:.2f}", f"{report['arma']['lb_p']:.4f}"],
            ["ARIMA", str(report["arima_order"]), f"{report['arima']['rmse']:.3f}", f"{report['arima']['aic']:.2f}", f"{report['arima']['bic']:.2f}", f"{report['arima']['lb_p']:.4f}"]]
    story += [make_table(rows, [2.0*cm, 2.2*cm, 3.0*cm, 2.2*cm, 2.2*cm, 2.5*cm], font=7), Spacer(1, 7),
              Paragraph(safe(report["interpretation"]), styles["BodySmall2"]),
              Paragraph("Nota metodológica: AIC y BIC no deben compararse directamente entre ARMA (d=0) y ARIMA (d≥1), porque utilizan transformaciones distintas. La selección se apoya principalmente en el RMSE de validación y el diagnóstico de residuos.", styles["Tiny2"]),
              PageBreak(),
              section("4. Pronóstico y escenarios"),
              Paragraph(f"Pronóstico del modelo {best_label}{best_order}. El escenario central corresponde al valor esperado y los límites muestran el intervalo de confianza estadístico del 95%.", styles["BodySmall2"])]
    # Tabla resumida de tres puntos del horizonte
    positions = sorted(set([0, max(0, len(fc)//2), len(fc)-1]))
    forecast_rows = [["Período", "Escenario bajo", "Escenario central", "Escenario alto"]]
    for pos in positions:
        idx = fc.index[pos]
        label = idx.strftime("%b-%Y") if hasattr(idx, "strftime") else f"Período {pos+1}"
        forecast_rows.append([label, f"{fc['inferior'].iloc[pos]:,.2f}", f"{fc['pronostico'].iloc[pos]:,.2f}", f"{fc['superior'].iloc[pos]:,.2f}"])
    story += [make_table(forecast_rows, [3.2*cm, 4.0*cm, 4.5*cm, 4.0*cm], header_color=lilac), Spacer(1, 8),
              chart_image("validation"), Spacer(1, 4), chart_image("forecast"),
              Paragraph(f"Para una planificación prudente, considere también el escenario bajo del último período ({final_low:,.2f} {unit}) y no únicamente el escenario central ({final_fc:,.2f} {unit}).", styles["Callout2"]),
              PageBreak(),
              section("5. Riesgos y cautelas"),
              Paragraph("• El pronóstico supone que la dinámica histórica continuará; no incorpora automáticamente cambios extraordinarios, campañas, promociones ni factores externos.<br/>"
                        f"• La evaluación utiliza una ventana de validación de {report['h']} períodos; el desempeño puede variar al incorporar nuevos datos.<br/>"
                        "• El intervalo del 95% expresa incertidumbre estadística y no garantiza que el valor futuro quede dentro del rango.<br/>"
                        "• Revise la autocorrelación de los residuos: un valor p de Ljung-Box inferior a 0,05 advierte que puede persistir estructura no explicada.", styles["BodySmall2"]),
              section("6. Recomendaciones de acción"),
              Paragraph(f"• Utilice el escenario central ({final_fc:,.2f} {unit}) como referencia de planificación y mantenga capacidad de respuesta ante el escenario bajo ({final_low:,.2f}).<br/>"
                        f"• Considere la variación estimada de {growth:+.1f}% al definir metas, compras, inventario o recursos, según la naturaleza de la variable.<br/>"
                        "• Compare periódicamente los valores reales con el rango pronosticado y vuelva a estimar los modelos cuando disponga de nuevos datos.<br/>"
                        f"• Revise los residuos del modelo recomendado; su Ljung-Box p-valor es {best_model['lb_p']:.4f}.", styles["BodySmall2"]),
              section("7. Ficha técnica")]
    tech = [["Concepto", "Detalle"],
            ["Variable", variable],
            ["Observaciones", str(report["n"])],
            ["ADF en niveles", f"Estadístico {report['adf_level']['stat']:.4f}; p-valor {report['adf_level']['p']:.4f}"],
            ["ADF primera diferencia", f"Estadístico {report['adf_diff']['stat']:.4f}; p-valor {report['adf_diff']['p']:.4f}"],
            ["Órdenes configurados", f"ARMA{report['arma_order']} y ARIMA{report['arima_order']}"],
            ["Horizonte", f"{report['h']} períodos"],
            ["Intervalo", "95%"],
            ["Herramientas", "Python, Streamlit, statsmodels y ReportLab"]]
    story += [make_table(tech, [5.0*cm, 11.2*cm], header_color=blue, font=7.4), Spacer(1, 12),
              Paragraph(f"<b>Elaborado con TimeLab · Simulador ARMA vs. ARIMA</b><br/>Generado el {generated}. Informe automático basado en los datos y parámetros seleccionados.", styles["Sub2"])]
    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    return buff.getvalue()

# ---------- Encabezado ----------
st.markdown("""
<div class="hero">
 <div class="eyebrow">LABORATORIO DE ANALÍTICA · CON314</div>
 <h1>TimeLab — Simulador ARMA vs. ARIMA</h1>
 <p>Explora, estima y compara modelos de series temporales para convertir datos en decisiones empresariales.</p>
</div>
""", unsafe_allow_html=True)

# ---------- Barra lateral ----------
st.sidebar.markdown("## ⚙️ Configuración")
st.sidebar.caption("Carga tu serie o genera datos de demostración.")
source = st.sidebar.radio("Origen de datos", ["Simular serie", "Cargar archivo CSV"], horizontal=False)
if source == "Cargar archivo CSV":
    uploaded = st.sidebar.file_uploader("Sube tu archivo", type=["csv"])
    st.sidebar.caption("Formato esperado: columnas 'fecha' (opcional) y 'valor'.")
    if uploaded is not None:
        try:
            raw = pd.read_csv(uploaded)
            data = prepare_data(raw)
            st.session_state["data"] = data
        except Exception as e:
            st.sidebar.error(str(e))
else:
    pattern = st.sidebar.selectbox("Comportamiento de la serie", ["Tendencia con estacionalidad","Estacionaria","Tendencia lineal"])
    n_sim = st.sidebar.slider("Número de observaciones", 50, 300, 120, 10)
    seed = st.sidebar.number_input("Semilla aleatoria", 1, 9999, 42)
    st.session_state["data"] = prepare_data(simulate_series(n_sim, seed, pattern))

if "data" not in st.session_state:
    st.session_state["data"] = prepare_data(simulate_series())
data = st.session_state["data"]

st.sidebar.divider()
st.sidebar.markdown("### Parámetros del modelo")
p = st.sidebar.slider("p · orden autorregresivo", 0, 5, 2)
d = st.sidebar.slider("d · diferenciación ARIMA", 1, 2, 1)
q = st.sidebar.slider("q · orden media móvil", 0, 5, 1)
h_max = max(5, min(30, len(data)//4))
h = st.sidebar.slider("h · horizonte / validación", 5, h_max, min(12,h_max))
st.sidebar.caption(f"Serie cargada: {len(data)} observaciones")
st.sidebar.markdown("---")
st.sidebar.markdown("<span class='small-muted'>TimeLab · Diseño académico 2026-II</span>", unsafe_allow_html=True)

# ---------- Navegación superior ----------
mode = st.segmented_control("Vista del simulador", ["ARMA", "ARIMA", "Comparación"], default="Comparación", key="mode")
if mode is None: mode = "Comparación"

arma_order = (p,0,q)
arima_order = (p,d,q)

# ---------- Ajuste y validación ----------
try:
    values = data["valor"].astype(float)
    train, test = values.iloc[:-h], values.iloc[-h:]
    adf_level = adf_result(values)
    adf_diff = adf_result(values.diff().dropna())
    arma_val = fit_model(train, arma_order)
    arima_val = fit_model(train, arima_order)
    arma_pred = arma_val.get_forecast(steps=h).predicted_mean
    arima_pred = arima_val.get_forecast(steps=h).predicted_mean
    arma_rmse = rmse(test, arma_pred)
    arima_rmse = rmse(test, arima_pred)
    arma_full = fit_model(values, arma_order)
    arima_full = fit_model(values, arima_order)
    arma_fc = forecast_frame(arma_full,h,data.index)
    arima_fc = forecast_frame(arima_full,h,data.index)
    arma_resid = np.asarray(arma_val.resid)
    arima_resid = np.asarray(arima_val.resid)
    arma_lb = acorr_ljungbox(arma_resid, lags=[min(10,max(1,len(arma_resid)//5))], return_df=True)
    arima_lb = acorr_ljungbox(arima_resid, lags=[min(10,max(1,len(arima_resid)//5))], return_df=True)
    arma_metrics = {"rmse":arma_rmse,"aic":arma_full.aic,"bic":arma_full.bic,"lb_p":float(arma_lb["lb_pvalue"].iloc[0])}
    arima_metrics = {"rmse":arima_rmse,"aic":arima_full.aic,"bic":arima_full.bic,"lb_p":float(arima_lb["lb_pvalue"].iloc[0])}
except Exception as e:
    st.error(f"No fue posible estimar los modelos con esta configuración: {e}")
    st.info("Prueba reducir p o q, cambiar d o revisar que la serie tenga variación suficiente.")
    st.stop()

best = "ARMA" if arma_rmse < arima_rmse else "ARIMA"
gap = abs(arma_rmse-arima_rmse)
relative = gap / max(min(arma_rmse, arima_rmse), 1e-9) * 100
best_rmse = min(arma_rmse, arima_rmse)
lb_best = arma_metrics["lb_p"] if best=="ARMA" else arima_metrics["lb_p"]
if relative < 3:
    recommendation = "Los dos modelos muestran errores de validación muy cercanos. No hay una ventaja predictiva clara; conviene priorizar simplicidad, estabilidad y diagnóstico de residuos."
else:
    recommendation = f"El modelo {best} presenta el menor RMSE en los últimos {h} periodos reservados para validación ({best_rmse:.3f}). En esta muestra ofrece el pronóstico más preciso. Verifica también sus residuos y considera que el resultado puede cambiar con nuevos datos."
if lb_best < 0.05:
    recommendation += " Atención: la prueba de Ljung-Box sugiere autocorrelación residual; el modelo podría no haber capturado toda la dinámica temporal."

# ---------- KPI ----------
k1,k2,k3,k4 = st.columns(4)
for col, label, val, note in [
    (k1,"OBSERVACIONES",f"{len(data)}","Registros disponibles"),
    (k2,"RMSE ARMA",f"{arma_rmse:.3f}",f"Orden {arma_order}"),
    (k3,"RMSE ARIMA",f"{arima_rmse:.3f}",f"Orden {arima_order}"),
    (k4,"MENOR ERROR",best,"Según validación"),
]:
    col.markdown(f"<div class='kpi'><div class='kpi-label'>{label}</div><div class='kpi-value'>{val}</div><div class='kpi-note'>{note}</div></div>",unsafe_allow_html=True)
st.write("")

# ---------- Vista principal ----------
if mode == "ARMA":
    st.subheader("Modelo ARMA · d = 0")
    st.markdown("<div class='info'>ARMA combina una parte autorregresiva (p) y una parte de medias móviles (q). Se aplica a series estacionarias.</div>",unsafe_allow_html=True)
    fig=series_chart(data,[("ARMA",arma_fc,"#E98BA8")],"Serie observada y pronóstico ARMA")
    st.plotly_chart(fig,use_container_width=True)
    st.markdown(f"<div class='interpret'><b>Interpretación del gráfico:</b> la línea azul representa los datos históricos; la línea coral es el pronóstico ARMA y la franja sombreada representa su intervalo de confianza del 95 %. El pronóstico tiende a reflejar la dinámica de una serie estacionaria.</div>",unsafe_allow_html=True)
    st.markdown("#### Indicadores del modelo")
    st.dataframe(pd.DataFrame([{"Indicador":"RMSE de validación","Resultado":arma_rmse},{"Indicador":"AIC","Resultado":arma_metrics["aic"]},{"Indicador":"BIC","Resultado":arma_metrics["bic"]},{"Indicador":"Ljung-Box p-valor","Resultado":arma_metrics["lb_p"]}]),hide_index=True,use_container_width=True)
elif mode == "ARIMA":
    st.subheader("Modelo ARIMA · d ≥ 1")
    st.markdown("<div class='info'>ARIMA incorpora diferenciación para modelar series que presentan tendencia o no son estacionarias en niveles.</div>",unsafe_allow_html=True)
    fig=series_chart(data,[("ARIMA",arima_fc,"#9A86C7")],"Serie observada y pronóstico ARIMA")
    st.plotly_chart(fig,use_container_width=True)
    st.markdown(f"<div class='interpret'><b>Interpretación del gráfico:</b> la línea azul muestra la serie histórica; la línea lila representa el pronóstico ARIMA y la banda sombreada su intervalo del 95 %. La diferenciación ayuda a modelar la tendencia estocástica cuando corresponde.</div>",unsafe_allow_html=True)
    st.markdown("#### Indicadores del modelo")
    st.dataframe(pd.DataFrame([{"Indicador":"RMSE de validación","Resultado":arima_rmse},{"Indicador":"AIC","Resultado":arima_metrics["aic"]},{"Indicador":"BIC","Resultado":arima_metrics["bic"]},{"Indicador":"Ljung-Box p-valor","Resultado":arima_metrics["lb_p"]}]),hide_index=True,use_container_width=True)
else:
    st.subheader("Comparación de pronósticos")
    fig=series_chart(data,[("ARMA",arma_fc,"#E98BA8"),("ARIMA",arima_fc,"#8F7AB9")],"Pronósticos ARMA y ARIMA con IC del 95 %")
    st.plotly_chart(fig,use_container_width=True)
    st.markdown("<div class='interpret'><b>Interpretación del gráfico:</b> compara la trayectoria histórica con los pronósticos de ambos modelos. Las bandas muestran la incertidumbre al 95 %. Una banda más estrecha no garantiza por sí sola mayor precisión: revisa el RMSE obtenido con datos que no participaron en la estimación.</div>",unsafe_allow_html=True)
    comp=pd.DataFrame([
        {"Modelo":"ARMA","Orden":str(arma_order),"RMSE validación":arma_rmse,"AIC":arma_metrics["aic"],"BIC":arma_metrics["bic"],"Ljung-Box p":arma_metrics["lb_p"]},
        {"Modelo":"ARIMA","Orden":str(arima_order),"RMSE validación":arima_rmse,"AIC":arima_metrics["aic"],"BIC":arima_metrics["bic"],"Ljung-Box p":arima_metrics["lb_p"]},
    ])
    st.markdown("#### Tabla comparativa")
    st.dataframe(comp.style.format({"RMSE validación":"{:.3f}","AIC":"{:.2f}","BIC":"{:.2f}","Ljung-Box p":"{:.4f}"}),hide_index=True,use_container_width=True)
    st.markdown("<div class='warning'><b>Precaución metodológica:</b> el AIC y el BIC solo son comparables cuando los modelos se estiman sobre la misma serie y con el mismo d. No compares directamente ARMA (d=0) con ARIMA (d≥1), porque se estiman sobre series transformadas distintas. Para elegir entre ambos, utiliza el RMSE de validación y el diagnóstico de residuos.</div>",unsafe_allow_html=True)

# ---------- Diagnósticos ----------
st.divider()
st.subheader("Diagnóstico y estacionariedad")
t1,t2,t3=st.tabs(["ADF · Estacionariedad","Residuos · ARMA","Residuos · ARIMA"])
with t1:
    a,b=st.columns(2)
    with a:
        st.metric("ADF en niveles · p-valor",f"{adf_level['p']:.4f}",help="H0: la serie tiene raíz unitaria.")
        st.caption(f"Estadístico: {adf_level['stat']:.4f} · Rezagos: {adf_level['lags']}")
    with b:
        st.metric("ADF primera diferencia · p-valor",f"{adf_diff['p']:.4f}",help="H0: la primera diferencia tiene raíz unitaria.")
        st.caption(f"Estadístico: {adf_diff['stat']:.4f} · Rezagos: {adf_diff['lags']}")
    if adf_level["p"] < .05:
        adf_text="En niveles se rechaza la hipótesis nula de raíz unitaria al 5 %; existe evidencia de estacionariedad."
    else:
        adf_text="En niveles no se rechaza la hipótesis nula al 5 %; no hay evidencia suficiente para afirmar estacionariedad."
    if adf_diff["p"] < .05:
        adf_text += " En primera diferencia sí se rechaza la hipótesis nula, lo que sugiere que diferenciar una vez puede ser suficiente."
    else:
        adf_text += " La primera diferencia tampoco muestra evidencia suficiente de estacionariedad según ADF."
    st.markdown(f"<div class='interpret'><b>Interpretación ADF:</b> {adf_text} La prueba es una guía estadística y debe complementarse con inspección visual y conocimiento del negocio.</div>",unsafe_allow_html=True)
    st.caption("Nivel de significancia utilizado: 5 %. La hipótesis nula de ADF establece que existe raíz unitaria.")
with t2:
    st.plotly_chart(residual_fig(arma_resid),use_container_width=True)
    lbp=arma_metrics["lb_p"]
    text_lb=("No se rechaza la hipótesis nula de ausencia de autocorrelación hasta el rezago evaluado; los residuos son compatibles con ruido blanco." if lbp>=.05 else "Se rechaza la hipótesis nula; persiste autocorrelación en los residuos y el modelo puede requerir ajustes.")
    st.markdown(f"<div class='interpret'><b>Interpretación de residuos ARMA:</b> se espera que los residuos oscilen alrededor de cero sin patrones claros. {text_lb} Ljung-Box p = {lbp:.4f}.</div>",unsafe_allow_html=True)
with t3:
    st.plotly_chart(residual_fig(arima_resid),use_container_width=True)
    lbp=arima_metrics["lb_p"]
    text_lb=("No se rechaza la hipótesis nula de ausencia de autocorrelación hasta el rezago evaluado; los residuos son compatibles con ruido blanco." if lbp>=.05 else "Se rechaza la hipótesis nula; persiste autocorrelación en los residuos y el modelo puede requerir ajustes.")
    st.markdown(f"<div class='interpret'><b>Interpretación de residuos ARIMA:</b> se espera que los residuos oscilen alrededor de cero sin patrones claros. {text_lb} Ljung-Box p = {lbp:.4f}.</div>",unsafe_allow_html=True)

# ---------- Fórmulas ----------
st.divider()
with st.expander("Ver fundamento matemático · ecuaciones ARMA y ARIMA",expanded=False):
    st.markdown("**Modelo ARMA(p,q)**")
    st.latex(r"\phi(B)(Y_t-\mu)=\theta(B)\varepsilon_t")
    st.latex(r"Y_t=c+\phi_1Y_{t-1}+\cdots+\phi_pY_{t-p}+\varepsilon_t+\theta_1\varepsilon_{t-1}+\cdots+\theta_q\varepsilon_{t-q}")
    st.markdown("**Modelo ARIMA(p,d,q)**")
    st.latex(r"\phi(B)(1-B)^dY_t=c+\theta(B)\varepsilon_t")
    st.markdown("Donde B es el operador de rezago, p el orden autorregresivo, d el número de diferenciaciones, q el orden de medias móviles y εₜ el término de error.")

# ---------- Interpretación y exportación ----------
st.divider()
st.subheader("Interpretación gerencial")
st.markdown(f"<div class='section-card'><div class='eyebrow' style='color:#9A789E'>LECTURA AUTOMÁTICA DE RESULTADOS</div><h3 style='margin-top:8px'>{best} · menor RMSE observado</h3><p style='color:#4F5C72'>{recommendation}</p><p style='font-size:12px;color:#8791A4'>La recomendación es válida para esta serie, configuración y ventana de validación; no constituye garantía de resultados futuros.</p></div>",unsafe_allow_html=True)

st.write("")
c1,c2=st.columns([1,2])
with c1:
    report={"n":len(data),"h":h,"arma_order":arma_order,"arima_order":arima_order,"adf_level":adf_level,"adf_diff":adf_diff,
            "arma":arma_metrics,"arima":arima_metrics,"interpretation":recommendation,"best":best,
            "values":values.to_numpy(),"test_values":test.to_numpy(),"arma_test":np.asarray(arma_pred),
            "arima_test":np.asarray(arima_pred),"forecast":(arma_fc if best == "ARMA" else arima_fc),
            "variable":"Valor de la serie","unit":"unidades"}
    pdf_bytes=make_pdf(report)
    st.download_button("📄 Exportar PDF completo",data=pdf_bytes,file_name="informe_comparacion_ARMA_ARIMA.pdf",mime="application/pdf",use_container_width=True,type="primary")
with c2:
    st.caption("El informe PDF incluye resumen ejecutivo, configuración, prueba ADF, tabla comparativa, recomendación y advertencia sobre AIC/BIC.")
st.caption("Nota: la calidad del pronóstico depende de la calidad, frecuencia y longitud de la serie. Revisa los supuestos antes de utilizar los resultados para decisiones empresariales.")
