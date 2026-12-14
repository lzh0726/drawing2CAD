"""Local, single-use feature removal on a final solid. Parse only, never execute CAD."""
import ast
from collections import Counter

from evo_geometry import method, replace_at
from iter25_cut_screen import programs


HOLES={'hole','cboreHole','cskHole'}
CUTS={'cutBlind','cutThruAll'}
POSITION={'pushPoints','center','moveTo','rarray','polarArray'}
PROFILES={'rect','circle','slot2D','ellipse','polygon'}
FINISH={'translate','rotate','clean','val'}
SOLIDS=HOLES|CUTS|FINISH|{'cut','union','extrude','revolve','intersect','box','cylinder',
                         'loft','sweep','sphere','shell','chamfer','fillet','mirror'}


def simple(call):
    # No calls, unpacking, assignment or control flow in the deleted arguments.
    return not any(isinstance(x,(ast.Call,ast.Starred,ast.NamedExpr,ast.IfExp,ast.Lambda,ast.comprehension))
                   or isinstance(x,ast.keyword) and x.arg is None
                   for a in call.args+call.keywords for x in ast.walk(a))


def rollback(node):
    op=method(node)
    if op not in HOLES|CUTS|{'cut','shell'} or not simple(node):return
    prev=node.func.value
    if op=='cut':
        if len(node.args)==1 and not node.keywords and isinstance(node.args[0],ast.Name):
            return prev
        return
    if op=='shell':
        if len(node.args)!=1 or node.keywords:return
        if method(prev)!='faces':return prev
    else:
        if op in CUTS:
            if method(prev) not in PROFILES or not simple(prev):return
            prev=prev.func.value
        while method(prev) in POSITION:
            if not simple(prev):return
            prev=prev.func.value
        if method(prev)!='workplane' or not simple(prev):return
        prev=prev.func.value
    if method(prev)=='faces' and simple(prev):
        return prev.func.value


def variants(code):
    """Return up to two (operation, source) alternatives, each removing one feature."""
    try:tree=ast.parse(code)
    except (ValueError,SyntaxError,RecursionError):return []
    live,bindings,deps,reads={},{},{},Counter()
    for stmt in tree.body:
        if isinstance(stmt,ast.Expr) and isinstance(stmt.value,ast.Constant):continue
        if not (isinstance(stmt,ast.Assign) and len(stmt.targets)==1 and isinstance(stmt.targets[0],ast.Name)):
            live.clear()  # Never walk through functions, branches, loops or unknown mutations.
            continue
        expr=stmt.value
        nodes=list(ast.walk(expr))
        if any(isinstance(x,(ast.NamedExpr,ast.Lambda,ast.comprehension,ast.IfExp)) for x in nodes):
            live.clear()
            continue
        origins=set()
        for x in nodes:
            if isinstance(x,ast.Name) and x.id in live:
                definition=live[x.id]
                bindings[x]=definition
                reads[definition]+=1
                origins.update(deps[definition])
        if any(isinstance(x,ast.Call) for x in nodes):origins.add(expr)
        deps[expr]=origins
        live[stmt.targets[0].id]=expr

    def solid(x):
        if isinstance(x,ast.Name):
            while isinstance(x,ast.Name):
                x=bindings.get(x)
                if not x or reads[x]!=1 or not deps[x]:return False
            return isinstance(x,ast.Call) and method(x) not in POSITION|PROFILES|{'faces','edges','workplane','Workplane'}
        return method(x) in SOLIDS

    node=live.get('result')
    if not node or reads[node]:return []
    out=[]
    while node and len(out)<2:
        if isinstance(node,ast.Name):
            node=bindings.get(node)
            if reads[node]!=1:break
            continue
        op=method(node)
        if op in FINISH and simple(node):
            node=node.func.value
            continue
        body=rollback(node)
        if not body or not solid(body):break
        if op=='cut':
            tool=node.args[0]
            if not solid(tool):break
            a=set().union(*(deps[bindings[x]] for x in ast.walk(body) if x in bindings))
            if a&deps[bindings[tool]]:break
        edited=replace_at(code,node,ast.get_source_segment(code,body))
        try:ast.parse(edited)
        except (SyntaxError,ValueError,RecursionError):break
        out.append((op,edited))
        node=body
    return out
