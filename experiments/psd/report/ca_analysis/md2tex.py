"""Convert the primer's Markdown subset (headings, paragraphs, lists, tables, quotes, $maths$,
**bold**, *italic*, `code`) to a standalone LaTeX document. Usage: md2tex.py in.md out.tex"""
import re, sys

UNI = {'→': r'$\to$', '≤': r'$\le$', '≥': r'$\ge$', '≈': r'$\approx$', '×': r'$\times$', '−': r'$-$',
       '÷': r'$\div$', 'μ': r'$\mu$', 'α': r'$\alpha$', 'ε': r'$\varepsilon$', 'θ': r'$\theta$',
       'τ': r'$\tau$', 'π': r'$\pi$', '–': '--', '—': '---', '’': "'", '‘': '`', '“': '``', '”': "''",
       '…': r'\dots{}', '·': r'$\cdot$', '§': r'\S{}', 'γ': r'$\gamma$', '±': r'$\pm$'}
ESC = {'\\': r'\textbackslash{}', '&': r'\&', '%': r'\%', '#': r'\#', '_': r'\_', '{': r'\{', '}': r'\}',
       '~': r'\textasciitilde{}', '^': r'\textasciicircum{}', '$': r'\$'}


def esc(t):
    t = ''.join(ESC.get(c, c) for c in t)
    return ''.join(UNI.get(c, c) for c in t)


def inline(t):
    out = []
    # split into maths, code and text segments
    for seg in re.split(r'(\$[^$]+\$|`[^`]+`)', t):
        if not seg:
            continue
        if seg.startswith('$'):
            out.append(seg)
        elif seg.startswith('`'):
            out.append(r'\texttt{' + esc(seg[1:-1]) + '}')
        else:
            s = esc(seg)
            s = re.sub(r'\*\*(.+?)\*\*', r'\\textbf{\1}', s)
            s = re.sub(r'(?<![\w*])\*(?!\s)(.+?)(?<!\s)\*(?![\w*])', r'\\emph{\1}', s)
            s = re.sub(r'"(.+?)"', r"``\1''", s)
            out.append(s)
    return ''.join(out)


def table(rows):
    cells = [[c.strip() for c in r.strip().strip('|').split('|')] for r in rows if not re.match(r'^\|[-:| ]+\|$', r.strip())]
    n = len(cells[0])
    col = '>{\\raggedright\\arraybackslash}X'
    two = ('>{\\raggedright\\arraybackslash\\hsize=0.6\\hsize}X'
           '>{\\raggedright\\arraybackslash\\hsize=1.4\\hsize}X')
    spec = '@{}' + (two if n == 2 else col * n) + '@{}'
    L = [r'\begin{center}\small', r'\begin{tabularx}{\linewidth}{' + spec + '}', r'\toprule',
         ' & '.join(r'\textbf{' + inline(c) + '}' for c in cells[0]) + r' \\', r'\midrule']
    L += [' & '.join(inline(c) for c in r) + r' \\' for r in cells[1:]]
    L += [r'\bottomrule', r'\end{tabularx}', r'\end{center}']
    return L


def convert(md):
    lines = md.split('\n')
    title = lines[0].lstrip('# ').strip()
    body, i = [], 1
    while i < len(lines):
        l = lines[i]
        if not l.strip():
            i += 1; continue
        if l.startswith('### '):
            body.append(r'\subsection*{' + inline(l[4:]) + '}'); i += 1
        elif l.startswith('## '):
            body.append(r'\section*{' + inline(l[3:]) + '}'); i += 1
        elif l.strip() == '---':
            body.append(r'\par\medskip\hrule\medskip'); i += 1
        elif l.startswith('|'):
            rows = []
            while i < len(lines) and lines[i].startswith('|'):
                rows.append(lines[i]); i += 1
            body += table(rows)
        elif l.startswith('> '):
            q = []
            while i < len(lines) and lines[i].startswith('>'):
                q.append(lines[i][1:].strip()); i += 1
            body += [r'\begin{quote}', inline(' '.join(q)), r'\end{quote}']
        elif re.match(r'^(- |\d+\. )', l):
            env = 'itemize' if l.startswith('- ') else 'enumerate'
            body.append(r'\begin{' + env + '}')
            while i < len(lines) and re.match(r'^(- |\d+\. )', lines[i]):
                item = re.sub(r'^(- |\d+\. )', '', lines[i]); i += 1
                body.append(r'\item ' + inline(item))
            body.append(r'\end{' + env + '}')
        else:
            p = []
            while i < len(lines) and lines[i].strip() and not re.match(r'^(#|\||> |- |\d+\. |---$)', lines[i]):
                p.append(lines[i].strip()); i += 1
            body.append(inline(' '.join(p)) + '\n')
    pre = r'''\documentclass[11pt]{article}
\usepackage[T1]{fontenc}
\usepackage[utf8]{inputenc}
\usepackage[a4paper, margin=2.2cm]{geometry}
\usepackage{times}
\usepackage{amsmath, amssymb}
\usepackage{booktabs, tabularx, array}
\usepackage[parfill]{parskip}
\usepackage{enumitem}
\setlist{itemsep=2pt, topsep=3pt}
\usepackage[hidelinks]{hyperref}
\usepackage{titlesec}
\titleformat{\section}{\large\bfseries}{}{0pt}{}
\titlespacing*{\section}{0pt}{12pt}{4pt}
\titleformat{\subsection}{\normalsize\bfseries}{}{0pt}{}
\titlespacing*{\subsection}{0pt}{8pt}{2pt}
\sloppy
\begin{document}
{\LARGE\bfseries ''' + inline(title) + r'''\par}
\vspace{2mm}
{\small Provider-selective on-policy distillation from black-box language models (CA report companion)\par}
\vspace{4mm}
'''
    return pre + '\n'.join(body) + '\n\\end{document}\n'


open(sys.argv[2], 'w').write(convert(open(sys.argv[1]).read()))
