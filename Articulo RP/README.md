# Artículo científico

Este directorio contiene el manuscrito en LaTeX del proyecto de clasificación biométrica multimodal.

## Estructura

Los archivos de contenido se incluyen en `main.tex` en este orden:

1. `01-Titulo.tex`
2. `02-Resumen.tex`
3. `03-Introduccion.tex`
4. `04-MarcoTeorico.tex`
5. `05-Metodologia.tex`
6. `06-Resultados.tex`
7. `07-Discusion.tex`
8. `08-Conclusiones.tex`

`biblio.bib` contiene las referencias y `Jornadas.cls` define el formato del artículo.

## 🛠️ Compilación

Para compilar el manuscrito completo y actualizar el PDF, abre una terminal en esta carpeta y ejecuta:

```bash
latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex
```

El resultado final se actualizará en el archivo `main.pdf`.
