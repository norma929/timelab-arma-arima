# TimeLab — Simulador ARMA vs. ARIMA

Aplicación académica en Streamlit para cargar o simular una serie temporal, estimar modelos ARMA y ARIMA, validar pronósticos y revisar diagnósticos.

## Requisitos
- Python 3.10 o superior
- Mínimo 50 observaciones numéricas en la columna `valor`
- CSV opcionalmente con columna `fecha`

## Instalación
```bash
pip install -r requirements.txt
```

## Ejecución
```bash
streamlit run app.py
```

## Archivo de ejemplo
`datos_ejemplo.csv` contiene 120 observaciones mensuales simuladas.

## Funciones incluidas
- Carga CSV o simulación de datos.
- Parámetros configurables p, d, q y horizonte h.
- Prueba ADF en niveles y primera diferencia.
- Estimación ARMA (d=0) y ARIMA (d>=1).
- Validación con los últimos h datos y cálculo RMSE.
- Pronósticos con intervalos de confianza del 95 %.
- Diagnóstico de residuos y prueba Ljung-Box.
- Interpretación automática en lenguaje gerencial.
- Exportación de un informe PDF.

## Nota metodológica
AIC y BIC solo son comparables entre modelos estimados sobre la misma serie y con el mismo d. Para comparar ARMA (d=0) frente a ARIMA (d>=1), se utiliza el RMSE sobre datos de validación y el diagnóstico de residuos.

## Estructura
- `app.py`: aplicación Streamlit.
- `requirements.txt`: dependencias.
- `datos_ejemplo.csv`: serie de demostración.
