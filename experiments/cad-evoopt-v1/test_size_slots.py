import ast
import unittest

from size_slots import dimensions, prescribe


class SizeSlotsTests(unittest.TestCase):
    def test_length_slots_only(self):
        code='r = p.box(60,30,2,centered=True).rect(xLen=1,yLen=45).circle(30).slot2D(90,2,45)'
        self.assertEqual([v for _,v,_ in dimensions(code)],[60,30,2,1,45,30,90,2])
        code='r=p.extrude(until=45,taper=30).cutBlind(-2).hole(diameter=1,depth=2).translate((7,8,9))'
        self.assertEqual([v for _,v,_ in dimensions(code)],[45,-2,1,2])
        self.assertEqual(dimensions('r=p.workplane(offset=8).polygon(6,True).revolve(90).center(3,4)'),[])

    def test_tuple_shared_and_source(self):
        code='L,W,H = 60,30,2  # 保留\n结果=p.box(L,W,H).circle(H).translate((L/2,0,0))'
        self.assertEqual([t for _,_,t in dimensions(code)],['L','W','H'])
        self.assertEqual(prescribe(code,{0:70.,2:1.5}),code.replace('60,30,2','70.0,30,1.5'))
        code='结果=p.box(60,30,2)  # 保留'
        self.assertEqual(prescribe(code,{0:3.,1:7.,2:10.}),code.replace('60,30,2','3.0,7.0,10.0'))

    def test_reject_shared_angle_count_and_reassigned_names(self):
        code=('a=30\nb=a\nc=5\nd=3\nd=4\nr=p.box(a,c,d).slot2D(45,2,angle=b)\n'
              'for i in range(c): pass')
        self.assertEqual([v for _,v,_ in dimensions(code)],[45,2])
        self.assertEqual(dimensions('r=30\ns=p.circle(r).rotate((0,0,0),(0,0,1),r)'),[])

    def test_expressions_helper_and_limit(self):
        code=('secret_size=123\nh=p.circle(123)\nwall,arm_width,inner_radius=1,2,30\n'
              'r=p.rect(arm_width-2*wall,secret_size).circle(inner_radius/2).extrude(-wall)')
        dims=dimensions(code,2)
        self.assertEqual([tag for _,_,tag in dims],['wall','arm_width','inner_radius'])
        ast.parse(prescribe(code,{0:1.5},2))
        self.assertEqual(len(dimensions('r=p'+'.hole(1,2)'*6)),8)


if __name__=='__main__':
    unittest.main()
