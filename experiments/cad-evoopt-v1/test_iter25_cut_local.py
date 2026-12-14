"""Pure syntax tests. No CAD, cached case or remote access required."""
import ast
import unittest
from iter25_cut_local import variants


PRE='import cadquery as cq\npart=cq.Workplane("XY").box(12,8,8)\ntool=cq.Workplane("XY").cylinder(12,2)\n'


class LocalCut(unittest.TestCase):
    def test_removal(self):
        for base,suffix,op in [
            ('part','.cut(tool)','cut'),
            ('part.union(boss)','.cut(tool)','cut'),
            ('part','.faces(">Z").shell(-0.5)','shell'),
            ('cq.Workplane().rect(5,6).extrude(7)','.shell(-wall)','shell'),
            ('part','.faces(">Z").workplane(offset=0).center(1,2).rect(3,4).cutBlind(-5)','cutBlind'),
            ('part','.faces("<X").workplane().circle(3).cutThruAll()','cutThruAll'),
            ('part','.faces(">X").workplane().pushPoints([(1,1),(3,3)]).hole(1)','hole'),
            ('part','.faces(">Z").workplane().rarray(1,2,3,4).cboreHole(1,2,3)','cboreHole'),
            ('part','.faces("<Z").workplane().polarArray(5,0,360,6).cskHole(1,2,90)','cskHole')]:
            with self.subTest(op=op):
                head=PRE+'实体='+base
                tail='\nresult=实体.rotate((0,0,0),(0,1,0),90)\nresult=result.translate((0,2,3))'
                self.assertEqual(variants(head+suffix+tail),[(op,head+tail)])

    def test_individual(self):
        a='part=part.cut(tool)\n'
        b='part=part.faces(">Z").shell(-0.2)\n'
        c='result=part.faces(">X").workplane().center(1,0).circle(2).cutBlind(-1)'
        got=variants(PRE+a+b+c)
        self.assertEqual(got,[('cutBlind',PRE+a+b+'result=part'),('shell',PRE+a+'part=part\n'+c)])
        for _,source in got:ast.parse(source)

    def test_preserve_complex_upstream(self):
        prefix='def helper(x):\n    return x.cut(tool)\n'+PRE+'a=part.union(other).faces(">Z").workplane().pushPoints(holes).hole(2)\n'
        self.assertEqual(variants(prefix+'result=a.cut(tool)'),[
            ('cut',prefix+'result=a'),
            ('hole',prefix.split('a=part.union')[0]+'a=part.union(other)\nresult=a.cut(tool)')])

    def test_reject(self):
        for tail in [
            'result=','x=part.cut(tool)\nresult=part','result=part.cut(part)',
            'other=part\nresult=part.cut(other)','x=part.translate((1,0,0))\nresult=part.cut(x)',
            'x=part.cut(tool)\nother=x\nresult=x','alias=part\nother=part\nresult=alias.cut(tool)',
            'result=part.cut(tool)\na=result','result=part.cut(cutter())','result=part.cut(tool,clean=True)',
            'result=part.faces(">Z").workplane().rect(2,3).cutBlind(depth())',
            'result=part.faces(selector()).shell(-1)','result=part.cut(tool).cut(tool)',
            'result=part.workplane().hole(2)','wp=part.faces(">Z").workplane()\nresult=wp.hole(2)',
            'faces=part.faces(">Z")\nresult=faces.shell(-2)','result=part.faces(">Z").workplane().hole(fetch())',
            'result=part.faces(">Z").workplane().pushPoints([foo(x) for x in xs]).hole(2)',
            'for name in tools:\n    result=part.cut(name)','if ok:\n    result=part.cut(tool)',
            'def make():\n    return part.cut(tool)\nresult=make()',
            'result=part.cut(tool) if ok else part','result=f(part.cut(tool))',
            'result=part.cut(tool)\nresult=other.union(result)']:
            with self.subTest(tail=tail):
                self.assertEqual(variants(PRE+tail),[])


if __name__=='__main__':
    unittest.main()
