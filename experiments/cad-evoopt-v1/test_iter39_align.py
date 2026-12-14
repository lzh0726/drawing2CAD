"""Synthetic checks for soft alignment, with no mesh or dataset dependencies."""
import numpy as np
from iter39_align import aligned


def check():
    # An asymmetric partial-volume object, its translation and a doubled copy.
    rng=np.random.default_rng(42)
    small=rng.integers(0,256,size=(5,6,8),dtype=np.uint8)
    large=small.repeat(2,0).repeat(2,1).repeat(2,2)
    p=np.zeros((2,3,32,32,32),np.uint8)
    p[:,0,3:8,5:11,1:9]=small
    p[:,1,16:21,12:18,8:16]=small
    p[:,2,12:22,13:25,11:27]=large
    q=np.stack([p[0,0],p[1,2]])
    np.testing.assert_allclose(aligned(q,p),np.ones((2,3)),atol=1.e-12,rtol=0)

    # Perpendicular bars with matching inertia scales must stay perpendicular.
    q=np.zeros((1,32,32,32),np.float32)
    q[:,4:12,7:9,8]=255
    p=np.zeros((1,3,32,32,32),np.uint8)
    p[:,0,7:9,4:12,8]=255
    p[:,1,4:12,7:9,8]=51
    np.testing.assert_allclose(aligned(q,p),[[1/7,.2,0]],atol=1.e-12)
    np.testing.assert_array_equal(aligned(q*0,p),np.zeros((1,3)))

    # A unit cube scales by sqrt(2) to match a 2x1x1 bar. Its y,z extent goes
    # outside the grid at the corner. Moving the bar inward must not alter IoU.
    q=np.zeros((3,32,32,32),np.float32)
    q[0,:2,0,0]=255
    q[1,15:17,15,15]=255
    q[2,:2,0,0]=127.5
    p=np.zeros((3,3,32,32,32),np.uint8)
    p[:,:,7,8,9]=255
    expected=np.array([np.sqrt(2)-1,np.sqrt(2)-1,1/(2*np.sqrt(2))])
    for i in range(3):
        np.testing.assert_allclose(aligned(q,p),np.repeat(expected[:,None],3,axis=1),atol=1.e-12)
        q=q.transpose(0,2,3,1)
        p=p.transpose(0,1,3,4,2)
    print('aligned occupancy checks passed')


if __name__=='__main__':check()
