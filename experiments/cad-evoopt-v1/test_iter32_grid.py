import numpy as np
from iter32_grid import N,STEP,bounds,fraction,agreement


def block(low,high):
    corners=np.array([[i,j,k] for i in (0,1) for j in (0,1) for k in (0,1)],float)
    faces=[[0,1,3],[0,3,2],[4,6,7],[4,7,5],[0,4,5],[0,5,1],[2,3,7],[2,7,6],[0,2,6],[0,6,4],[1,5,7],[1,7,3]]
    return (low+corners[faces]*(np.asarray(high)-low))*STEP


def check():
    f=np.zeros((8,32,32),np.uint8)
    f[:,11:21,8:24]=255
    assert np.array_equal(bounds(f)[5],[[-60,-36],[60,36]])
    for j in range(3):
        p=block([-5,-4,-.1],[5,4,.1])
        g,odd=fraction(np.roll(p,j,axis=2))
        assert not odd and np.isclose(g.sum(),16) and np.isclose(g.max(),.1)
        assert np.count_nonzero(g.sum(tuple((a for a in range(3) if a!=(j+2)%3))))==2
    full=block([-8,-8,-8],[8,8,8])
    cavity=block([-6,-6,-6],[6,6,6])
    part,odd=fraction(np.concatenate([full,cavity]))
    assert not odd and part[16,16,16]==0 and part.sum()==16**3-12**3
    whole,_=fraction(full)
    s=agreement(part[None],np.stack([part,whole],0)[None])
    assert np.allclose(s,[[1,1-(12/16)**3]])
    print('fraction tests passed')


if __name__=='__main__':check()
