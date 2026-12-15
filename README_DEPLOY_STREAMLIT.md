# NBA EDGE — despliegue en Streamlit Community Cloud

## Archivos requeridos en la raíz

- `app_nba.py`
- `nba_data_provider.py`
- `requirements.txt`
- `nba_data_cache/` (el workflow agrega CSV y `manifest.json`)
- `.github/workflows/update_data.yml`
- `scripts/update_data.py`

## Preparar datos antes del primer Deploy

1. Subir todos los archivos al repositorio de GitHub.
2. En GitHub, abrir **Actions** y habilitar workflows si GitHub lo solicita.
3. Ejecutar **Update NBA data cache** > **Run workflow**. Dejar `games_per_team=25`.
4. Esperar a que termine y comprobar que el workflow haya agregado CSV para las temporadas anterior y actual.
5. Verificar que `nba_data_cache/manifest.json` indique fuente, fecha UTC, cantidad de filas, partidos y equipos.

El workflow se ejecuta automáticamente cada día y actualiza los snapshots versionados. Si NBA.com Stats falla, usa ESPN Site API pública sin API key. El código de la app lee primero los CSV incluidos en el repo y no llama a `stats.nba.com` durante el arranque normal si esos CSV existen.

## Deploy en Streamlit Community Cloud

1. Ir a https://share.streamlit.io/ e iniciar sesión con GitHub.
2. Seleccionar **New app**.
3. Elegir el repositorio, la rama que contiene los cambios y `app_nba.py` como **Main file path**.
4. En Advanced settings, seleccionar Python 3.11.
5. Pulsar **Deploy**.

Community Cloud reconoce `requirements.txt`; `requirements_nba_ev.txt` queda como copia para ejecución local. Para evitar ambigüedad de gestores, mantener un único archivo de dependencias activo en la raíz (el `requirements.txt`).

## Refresco manual

En GitHub > Actions > Update NBA data cache > Run workflow. El commit automático actualiza los archivos de caché; Community Cloud despliega de nuevo al detectar el commit.

## Notas de fiabilidad

- Los endpoints ESPN son públicos y no requieren clave, pero no son una API contractual; el parser valida columnas y conserva snapshots previos si el formato cambia.
- Los datos pre-generados en GitHub son la ruta normal de inicio, no una llamada externa en cada visita.
- La caché del filesystem de Streamlit Community Cloud puede ser efímera; versionar los CSV en el repositorio es intencional.
- Si el workflow no logra refrescar una temporada, no reemplaza un CSV existente por uno vacío.
