"""Static Dev60 screen of optional subtractive operations. Never execute input code."""
import ast
from collections import Counter
import hashlib
import json
import os
from pathlib import Path

from bench_manifest import RUN, digest, read, write
from evo_geometry import method, replace_at

I=RUN/'iteration2'
OUT=I/'cut_screen_dev'
SOURCE='4bebe16ddba2affe8e99ba0fa87900b97c24d0ec91ba3eebd91940409cd5fc13'
METHODS=set(('box sphere cylinder cone rect polygon circle ellipse slot2D polyline lineTo '
             'moveTo close center extrude revolve loft translate rotate mirror clean val '
             'faces edges workplane hole chamfer fillet cut shell').split())


def variants(code):
    """Return (operation, source) newest first. Trace only direct construction of result."""
    try:
        tree=ast.parse(code)
    except (SyntaxError,ValueError,RecursionError):
        return []
    modules=set()
    bodies={}

    def simple_args(node):
        for arg in node.args+node.keywords:
            for n in ast.walk(arg):
                if isinstance(n,(ast.Call,ast.Starred)) or isinstance(n,ast.Name) and bodies.get(n.id):
                    return False
        return True

    def trace(node):
        if isinstance(node,ast.Name):
            return bodies.get(node.id)
        op=method(node)
        if op=='Workplane' and isinstance(node.func.value,ast.Name) and node.func.value.id in modules and simple_args(node):
            return {node},[]
        if op not in METHODS:return
        parent=trace(node.func.value)
        if not parent:return
        roots,edits=parent
        if op=='cut':
            if len(node.args)!=1 or node.keywords:return
            tool=trace(node.args[0])
            if not tool or roots&tool[0]:return
            return roots|tool[0],edits+[(node,node.func.value)]
        if not simple_args(node):return
        if (op=='shell' and method(node.func.value)=='faces' and
                len(node.args)==1 and not node.keywords):
            return roots,edits+[(node,node.func.value.func.value)]
        return parent

    for s in tree.body:
        if isinstance(s,ast.Import):
            modules.update(a.asname or a.name for a in s.names if a.name=='cadquery')
            continue
        if isinstance(s,ast.ImportFrom):continue
        if isinstance(s,(ast.FunctionDef,ast.ClassDef)):
            if s.name in modules or s.name in bodies:return []
            continue
        if isinstance(s,ast.Expr) and isinstance(s.value,ast.Constant):continue
        if not isinstance(s,ast.Assign) or len(s.targets)!=1:return []
        if any(isinstance(n,(ast.Lambda,ast.comprehension,ast.NamedExpr,ast.IfExp)) for n in ast.walk(s)):return []
        if isinstance(s.targets[0],(ast.Tuple,ast.List)):
            if any(n.id in (modules|bodies.keys()) for n in ast.walk(s.targets[0]) if isinstance(n,ast.Name)):return []
            continue
        if not isinstance(s.targets[0],ast.Name) or s.targets[0].id in modules:return []
        bodies[s.targets[0].id]=trace(s.value)
    result=bodies.get('result')
    if not result:return []
    out=[]
    for node,receiver in reversed(result[1]):
        candidate=replace_at(code,node,ast.get_source_segment(code,receiver))
        try:ast.parse(candidate)
        except (SyntaxError,ValueError,RecursionError):continue
        out.append((method(node),candidate))
        if len(out)==2:break
    return out


def sha(code):
    return hashlib.sha256(code.encode()).hexdigest()


def programs():
    """Recover only the sealed Dev-Evolve winners, including pose and datum corrections."""
    folder=I/'pose_agreement_dev'
    assert digest(folder/'report.json')==SOURCE
    report=read(folder/'report.json')
    assert report['n']==60 and digest(folder/'sealed.json')==report['seal']
    locked=read(folder/'sealed.json')
    assert locked['protocol']==report['protocol']==digest(folder/'protocol.json')
    protocol=read(folder/'protocol.json')
    assert all(digest(Path(k))==v for k,v in protocol['scripts'].items())
    dev,pose,datum=I/'bank80/dev',I/'axis_dev',I/'axis_datum_dev'
    assert protocol['blind'][1:]==[digest(p/'sealed.json') for p in (dev,pose,datum)]
    original={r['id']:r['sha'] for r in read(dev/'sealed.json')}
    rotated={r['id']:r['hash'] for r in read(pose/'sealed.json')['rows']}
    offsets={r['id']:r for r in read(datum/'sealed.json')['rows']}
    picks=locked['choices']
    assert len(picks)==60 and picks.keys()==original.keys()==rotated.keys()==offsets.keys()
    winners=[]
    for i,q in sorted(picks.items()):
        arm=q['combined']
        move=offsets[i]
        if arm=='rotated':
            p=pose/'blind'/(i+'.json')
            assert digest(p)==rotated[i]
            item=read(p)
            assert item['id']==i and item['selected']!='prior'
            v=item['candidates'][item['selected']]
            assert v['ok'] and move['pose']==v['turn'] and move['source']==v['sha']==sha(v['program'])
            code=move['code'] if move['changed'] else v['program']
            if move['changed']:
                assert sha(code)==move['sha'] and code.startswith(v['program']+'\nresult = result.translate(')
        else:
            p=dev/'blind'/(i+'.json')
            assert digest(p)==original[i]
            item=read(p)
            assert item['id']==i and 'pose' not in move and not move['changed']
            code=item['codes'][arm]
            assert item['visual'][arm]['ok'] and sha(code)==item['visual'][arm]['sha']
        winners.append((i,arm,code))
    assert sum(a=='rotated' for i,a,c in winners)==11
    return winners,dict(source=SOURCE,seal=report['seal'],protocol=report['protocol'],inputs=protocol['blind'][1:],
                        datum_adjusted=sum(v['changed'] for v in offsets.values()))


def main():
    rows,proof=programs()
    counts,kinds,covered,forms=Counter(),Counter(),Counter(),Counter()
    for _,arm,code in rows:
        options=variants(code)
        counts[len(options)]+=1
        kinds.update(k for k,c in options)
        if options:covered[arm]+=1
        forms.update({method(n) for n in ast.walk(ast.parse(code)) if method(n) in ('cut','shell','cutBlind','cutThruAll','hole')})
    result=dict(n=len(rows),status='completed',script=digest(Path(__file__)),**proof,
        scope='Dev60 AST only. No execution, geometry or score.',
        programs_with_operation=forms,covered=len(rows)-counts[0],variants_per_program=counts,
        variants_by_operation=kinds,covered_by_arm=covered)
    write(OUT/'report.json',json.dumps(result,sort_keys=True).encode(),immutable=True)


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Assertions required')
    os.umask(0o077)
    main()
