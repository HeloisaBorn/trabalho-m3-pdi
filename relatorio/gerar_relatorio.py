"""Gera relatorio/relatorio_m3.docx e relatorio_m3.pdf a partir de relatorio_m3.md.

O Markdown vira HTML (capa, folha de rosto, sumário e corpo, com figuras e tabelas
numeradas), e o Microsoft Word, via COM do Windows, embute as figuras, monta o
sumário, ajusta margens e numeração de páginas e exporta o .docx e o PDF.
Sem Word, o HTML gerado pode ser aberto em outro editor.

Uso (na raiz do projeto): python relatorio/gerar_relatorio.py [--so-html]
Requer: pip install markdown
"""
import argparse
import html
import re
import subprocess
import sys
from pathlib import Path

import markdown
from PIL import Image

PASTA = Path(__file__).resolve().parent
ORIGEM = PASTA / "relatorio_m3.md"

INSTITUICAO = ["UNIVERSIDADE DO VALE DO ITAJAÍ", "CURSO DE CIÊNCIA DA COMPUTAÇÃO",
               "DISCIPLINA DE PROCESSAMENTO DE IMAGENS"]
AUTORES = ["Gustavo Corrêa de Mello", "Heloisa Cavalcante Born", "João Paulo Jorge Aimi"]
TITULO = "CLASSIFICAÇÃO DE IMAGENS DO FASHION-MNIST COM CNN: COMPARAÇÃO COM E SEM UPSCALING"
SUBTITULO = "Projeto Final M3"
NATUREZA = ("Relatório apresentado como requisito parcial para a avaliação M3 da disciplina de "
            "Processamento de Imagens do Curso de Ciência da Computação da Universidade do Vale do Itajaí.")
PROFESSOR = "Professor: Felipe Viel"
LOCAL_ANO = ["ITAJAÍ", "2026"]
MARCADOR_SUMARIO = "SUMARIO_AQUI"
QUEBRA = "<br clear=all style='mso-special-character:line-break;page-break-before:always'>"

CSS = """
body { font-family: Arial, sans-serif; font-size: 12pt; line-height: 150%; text-align: justify; }
p { margin: 0 0 6pt 0; }
h1 { font-size: 12pt; font-weight: bold; margin: 0 0 12pt 0; page-break-before: always; }
h2 { font-size: 12pt; font-weight: bold; margin: 12pt 0 6pt 0; }
li { margin-bottom: 3pt; }
pre { font-family: Consolas, monospace; font-size: 8.5pt; line-height: 115%; background: #F2F2F2;
      border: 1px solid #D0D0D0; padding: 4pt; text-align: left; }
code { font-family: Consolas, monospace; font-size: 10pt; }
table { border-collapse: collapse; width: 100%; font-size: 10pt; line-height: 115%; margin: 0 auto; }
th, td { border: 1px solid #000; padding: 2pt 4pt; text-align: left; vertical-align: top; }
th { background: #E7EEEC; font-weight: bold; }
.legenda { text-align: center; font-size: 10pt; margin: 10pt 0 3pt 0; page-break-after: avoid; }
.figura { text-align: center; margin: 0; page-break-after: avoid; }
.fonte { text-align: center; font-size: 10pt; margin: 3pt 0 10pt 0; }
.centro { text-align: center; }
.capa { text-align: center; font-weight: bold; }
.natureza { margin-left: 8cm; text-align: justify; font-size: 10pt; line-height: 115%; }
"""


def _pre_textuais() -> str:
    linhas = lambda itens, extra="": "".join(f'<p class="capa"{extra}>{html.escape(i)}</p>' for i in itens)
    capa = (linhas(INSTITUICAO) + '<p style="margin-top:3cm">&nbsp;</p>' + linhas(AUTORES)
            + '<p style="margin-top:3cm">&nbsp;</p>' + linhas([TITULO]) + f'<p class="centro">{SUBTITULO}</p>'
            + '<p style="margin-top:6cm">&nbsp;</p>' + linhas(LOCAL_ANO))
    rosto = (QUEBRA + linhas(AUTORES) + '<p style="margin-top:4cm">&nbsp;</p>'
             + linhas([TITULO]) + f'<p class="centro">{SUBTITULO}</p><p style="margin-top:1.5cm">&nbsp;</p>'
             + f'<p class="natureza">{html.escape(NATUREZA)}</p><p class="natureza">{PROFESSOR}</p>'
             + '<p style="margin-top:6cm">&nbsp;</p>' + linhas(LOCAL_ANO))
    sumario = (QUEBRA + '<p class="capa">SUMÁRIO</p>'
               f'<p>{MARCADOR_SUMARIO}</p>')
    return capa + rosto + sumario


def _figuras(corpo: str, caminhos: list) -> str:
    contador = 0

    def trocar(m):
        nonlocal contador
        contador += 1
        alt, src = html.unescape(m.group(1)), m.group(2)
        titulo, _, largura = alt.partition("|")
        caminho = (PASTA / src).resolve()
        if not caminho.exists():
            raise FileNotFoundError(f"Figura não encontrada: {caminho}")
        largura_px = round(float(largura or 15) / 2.54 * 96)
        w, h = Image.open(caminho).size
        altura_px = round(largura_px * h / w)
        caminhos.append(str(caminho))
        return (f'<p class="legenda">Figura {contador} – {html.escape(titulo)}</p>'
                f'<p class="figura"><img src="{caminho.as_uri()}" width="{largura_px}" height="{altura_px}">&nbsp;</p>'
                '<p class="fonte">Fonte: elaborado pelos autores.</p>')

    return re.sub(r'<p><img alt="([^"]*)" src="([^"]+)" ?/?></p>', trocar, corpo)


def _tabelas(corpo: str) -> str:
    contador = 0

    def legenda(m):
        nonlocal contador
        contador += 1
        return f'<p class="legenda">Tabela {contador} – {m.group(1)}</p>'

    corpo = re.sub(r"<p>Tabela: (.+?)</p>", legenda, corpo)
    return corpo.replace("</table>", '</table><p class="fonte">Fonte: elaborado pelos autores.</p>')


def _separar_listas(texto: str) -> str:
    """Insere a linha em branco que o Python-Markdown exige antes de uma lista."""
    saida, anterior = [], ""
    item = re.compile(r"^\s*(?:[-*]|\d+\.)\s")
    for linha in texto.splitlines():
        if item.match(linha) and anterior.strip() and not item.match(anterior) and not anterior.startswith(" "):
            saida.append("")
        saida.append(linha)
        anterior = linha
    return "\n".join(saida)


def gerar_html() -> tuple[Path, list]:
    texto = re.sub(r"<!--.*?-->", "", ORIGEM.read_text(encoding="utf-8"), flags=re.S)
    corpo = markdown.markdown(_separar_listas(texto), extensions=["tables", "fenced_code", "sane_lists"])
    caminhos = []
    corpo = _tabelas(_figuras(corpo, caminhos))
    documento = (f'<html><head><meta charset="utf-8"><title>{html.escape(TITULO)}</title>'
                 f"<style>{CSS}</style></head><body>{_pre_textuais()}{corpo}</body></html>")
    destino = PASTA / "relatorio_m3.html"
    destino.write_text(documento, encoding="utf-8")
    return destino, caminhos


POWERSHELL = r"""
param($html, $docx, $pdf, $marcador, $lista, $capitulo)
$ErrorActionPreference = 'Stop'
$w = New-Object -ComObject Word.Application
$w.Visible = $false
try {
  $d = $w.Documents.Open($html, $false, $true)
  $w.ActiveWindow.View.Type = 3
  $caminhos = @(Get-Content -LiteralPath $lista -Encoding UTF8)
  $formas = @($d.InlineShapes)
  if ($formas.Count -ne $caminhos.Count) { throw "Esperadas $($caminhos.Count) figuras, o Word achou $($formas.Count)." }
  for ($i = 0; $i -lt $formas.Count; $i++) {
    $r = $formas[$i].Range; $largura = $formas[$i].Width; $altura = $formas[$i].Height
    $formas[$i].Delete()
    $nova = $d.InlineShapes.AddPicture($caminhos[$i], $false, $true, $r)
    $nova.Width = $largura; $nova.Height = $altura
  }
  $ps = $d.PageSetup
  $ps.PaperSize = 7
  $ps.TopMargin = $w.CentimetersToPoints(3); $ps.LeftMargin = $w.CentimetersToPoints(3)
  $ps.BottomMargin = $w.CentimetersToPoints(2); $ps.RightMargin = $w.CentimetersToPoints(2)
  # Pré-textuais contam, mas sem número visível: seção nova antes do primeiro capítulo.
  $inicio = $d.Content
  if ($inicio.Find.Execute($capitulo)) {
    $inicio.Collapse(1)
    $inicio.InsertBreak(3)
    $corpo = $d.Sections($d.Sections.Count)
    $corpo.Headers(1).LinkToPrevious = $false
    $corpo.Headers(1).PageNumbers.Add(2, $true) | Out-Null
  }
  $r = $d.Content
  if ($r.Find.Execute($marcador)) {
    $r.Text = ''
    $d.TablesOfContents.Add($r, $true, 1, 2) | Out-Null
  }
  foreach ($t in @($d.TablesOfContents)) { $t.Update() }
  $d.SaveAs2($docx, 16)
  $d.ExportAsFixedFormat($pdf, 17)
  $d.Close($false)
} finally { $w.Quit() }
"""


def exportar_word(arquivo_html: Path, caminhos: list):
    script, lista = PASTA / "_exportar_word.ps1", PASTA / "_figuras.txt"
    script.write_text(POWERSHELL, encoding="utf-8-sig")
    lista.write_text("\n".join(caminhos), encoding="utf-8")
    try:
        subprocess.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(script),
                        str(arquivo_html), str(PASTA / "relatorio_m3.docx"), str(PASTA / "relatorio_m3.pdf"),
                        MARCADOR_SUMARIO, str(lista), "1 ENUNCIADO DO PROJETO"], check=True)
    finally:
        script.unlink(missing_ok=True)
        lista.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--so-html", action="store_true", help="gera só o HTML, sem o Word")
    args = parser.parse_args()
    arquivo, caminhos = gerar_html()
    print(f"HTML: {arquivo}")
    if args.so_html:
        return
    if sys.platform != "win32":
        sys.exit("A exportação para .docx e PDF usa o Word e só roda no Windows. Use --so-html.")
    exportar_word(arquivo, caminhos)
    print(f"Gerados: {PASTA / 'relatorio_m3.docx'} e {PASTA / 'relatorio_m3.pdf'}")


if __name__ == "__main__":
    main()
