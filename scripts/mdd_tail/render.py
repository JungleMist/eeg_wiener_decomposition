"""Compose a local, self-contained HTML reading copy. Relative evidence links stay intact."""
from __future__ import annotations
import argparse
import base64
from html import escape
import json
from pathlib import Path
import re
from scripts.icunet_pair.protocol import require, as_json, sha
from .inventory import DEFAULT

ASSETS=Path(__file__).parent/"web"


def inline(s, root, links):
    value=escape(s,quote=True)
    def link(m):
        name,src=m.groups()
        if not src.startswith("https://"):
            p=(root/src).resolve()
            require(p.is_relative_to(root.resolve()) and p.is_file() and "private" not in p.parts,
                    "Missing, private or unsafe evidence "+src)
        require(re.fullmatch(r"[a-zA-Z0-9+_./~:#?=-]+",src),"Unsupported link "+src)
        links.add(src)
        return '<a href="'+src+'">'+name+'</a>'
    value=re.sub(r"\[([^\]]+)\]\(([^)]+)\)",link,value)
    value=re.sub(r"\x60([^\x60]+)\x60",r"<code>\1</code>",value)
    value=re.sub(r"\*\*([^*]+)\*\*",r"<strong>\1</strong>",value)
    return value


def reading(source,root):
    """Render the particular headings, tables, lists, emphasis and figure syntax used here."""
    lines=source.splitlines()
    nodes=[]; toc=[]; links=set(); figures=[]
    m=0
    title=None
    index=0
    table_count=0
    fmt=lambda x:inline(x,root,links)
    while index<len(lines):
        t=lines[index].strip()
        index+=1
        if not t: continue
        if t.startswith("# "):
            require(title is None,"Duplicate title")
            title=escape(t[2:])
            nodes.append('<header><div class="kicker">ECMAD 　/　 记录质量复核　 <span>2026.12.27</span></div>'
                         '<h1>'+title+'</h1></header>')
        elif t.startswith("## "):
            m+=1
            if m>1: nodes.append("</section>")
            h=fmt(t[3:])
            anchor=f"part-{m:02d}"
            nodes.append(f'<section aria-labelledby="{anchor}"><h2 id="{anchor}"><em>{m:02d}</em>{h}</h2>')
            toc.append(f'<a href="#{anchor}"><span>{m:02d}</span>{h}</a>')
        elif t.startswith("### "):
            nodes.append('<h3>'+fmt(t[4:])+'</h3>')
        elif t.startswith("> "):
            nodes.append('<blockquote>'+fmt(t[2:])+'</blockquote>')
        elif t.startswith("!["):
            caption,rel=re.fullmatch(r"!\[(.+)\]\((figures/[0-9a-z_]+\.png)\)",t).groups()
            path=root/rel
            image=base64.b64encode(path.read_bytes()).decode("ascii")
            caption=escape(caption)
            figures.append(rel)
            nodes.append('<figure><button type="button" class="expand" aria-label="放大'+caption+
                         '"><img alt="'+caption+'" src="data:image/png;base64,'+image+
                         '"></button><figcaption>'+caption+'</figcaption></figure>')
        elif t.startswith("|"):
            rows=[t]
            while index<len(lines) and lines[index].strip().startswith("|"):
                rows.append(lines[index].strip());index+=1
            data=[[c.strip() for c in row.strip("|").split("|")] for row in rows]
            require(len(data)>=3 and len(set(map(len,data)))==1 and
                all(re.fullmatch(r":?---+:?",c) for c in data[1]),"Broken table "+t)
            table_count+=1
            label=fmt(data[0][0])+"等数据，可横向滚动"
            nodes.append('<div class="scroll" tabindex="0" role="region" aria-label="'+label+
                         '"><table><thead><tr>')
            def cells(row,tag):
                items=[]
                for c,align in zip(row,data[1],strict=True):
                    attr=' class="num"' if align.endswith(":") else ""
                    items.append(f"<{tag}{attr}>"+fmt(c)+f"</{tag}>")
                return "".join(items)
            nodes.append(cells(data[0],"th"))
            nodes.append("</tr></thead><tbody>")
            nodes.extend("<tr>"+cells(row,"td")+"</tr>" for row in data[2:])
            nodes.append("</tbody></table></div>")
        elif t.startswith("- "):
            items=[t[2:]]
            while index<len(lines) and lines[index].startswith("- "):
                items.append(lines[index][2:]);index+=1
            nodes.append("<ul>"+"".join("<li>"+fmt(v)+"</li>" for v in items)+"</ul>")
        else:
            require(not t.startswith("#"),"Unexpected level")
            nodes.append("<p>"+fmt(t)+"</p>")
    require(m>=1 and title and len(figures)==len(set(figures)),"Incomplete page")
    nodes.append("</section>")
    css=(ASSETS/"report.css").read_text()
    js=(ASSETS/"report.js").read_text()
    doc="""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="referrer" content="no-referrer">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src data:; script-src 'unsafe-inline'; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<title>"""+title+"""</title><style>"""+css+"""</style></head><body id="start">
<a class="skip" href="#body">跳至正文</a>
<div class="layout"><aside><div class="rail"><div class="brand">MDD　/　EC · EO</div>
<nav aria-label="报告章节">"""+"".join(toc)+"""</nav>
<div class="actions"><a href="#start">返回开头 ↑</a><button id="print" type="button">打印</button></div>
</div></aside>
<main id="body">"""+"\n".join(nodes)+"""<footer>ECMAD　·　MDD_EC 与 MDD_EO　／　记录边界、信号分解与模型解释</footer></main></div>
<dialog id="zoom"><form method="dialog"><button id="close" aria-label="关闭大图">关闭 ×</button></form>
<div class="large"><img alt=""></div></dialog>
<script>"""+js+"""</script></body></html>"""
    return doc,dict(tables=table_count,sections=m,inline_figures=figures,links=sorted(links))


def run(args):
    root=args.out
    parts=sorted((root/"notes").glob("[0-9][0-9]_*.md"))
    require(parts and parts[0].name.startswith("01_"),"Missing report summary")
    src="\n\n".join(p.read_text().strip() for p in parts)+"\n"
    doc,check=reading(src,root)
    (root/"report.md").write_text(src)
    (root/"report.html").write_text(doc)
    as_json(root/"report.json",dict(code=sha(__file__),**check,
        assets={f:sha(ASSETS/f) for f in ["report.css","report.js"]},
        notes={p.name:sha(p) for p in parts},hashes={n:sha(root/n) for n in ["report.md","report.html",*check["inline_figures"]]}))
    print("RENDERED",check["tables"],check["sections"],len(check["inline_figures"]),len(check["links"]))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,default=DEFAULT)
    run(p.parse_args())
