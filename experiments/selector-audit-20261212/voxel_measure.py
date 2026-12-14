def voxel_measure(pred, truth, cq):
    """Independent deterministic stencil measurement, imported inside the CPU sandbox."""
    import numpy as np
    import vtk
    from vtk.util.numpy_support import numpy_to_vtk, numpy_to_vtkIdTypeArray, vtk_to_numpy

    def capture(shape):
        box = shape.BoundingBox()
        length = max(box.xlen, box.ylen, box.zlen)
        vertices,triangles = shape.tessellate(max(1e-6,length*0.00035),0.10)
        xyz = np.asarray([p.toTuple() for p in vertices],dtype=np.float64)
        points = vtk.vtkPoints(); points.SetData(numpy_to_vtk(xyz,deep=True))
        cells = vtk.vtkCellArray()
        cells.SetData(numpy_to_vtkIdTypeArray(3*np.arange(len(triangles)+1,dtype=np.int64),deep=True),
                      numpy_to_vtkIdTypeArray(np.asarray(triangles,dtype=np.int64).ravel(),deep=True))
        poly = vtk.vtkPolyData(); poly.SetPoints(points); poly.SetPolys(cells)
        clean = vtk.vtkCleanPolyData(); clean.SetInputData(poly); clean.SetTolerance(1e-9); clean.Update()
        surface = clean.GetOutput()
        edges = vtk.vtkFeatureEdges(); edges.SetInputData(surface); edges.FeatureEdgesOff()
        edges.ManifoldEdgesOff(); edges.BoundaryEdgesOn(); edges.NonManifoldEdgesOn(); edges.Update()
        eigen,axes = np.linalg.eigh(np.asarray(cq.Shape.matrixOfInertia(shape),dtype=np.float64))
        scale = float(np.sqrt(np.abs(eigen).sum()/cq.Shape.computeMass(shape)))
        meta = dict(occt_volume=float(shape.Volume()),triangles=surface.GetNumberOfPolys(),
                    open_or_nonmanifold_edges=edges.GetOutput().GetNumberOfCells(),
                    bbox_center=describe(shape)['center'],center_of_mass=cq.Shape.centerOfMass(shape).toTuple(),
                    inertia_scale=scale)
        return surface, vtk_to_numpy(surface.GetPoints().GetData()).copy(), meta,axes

    def place(capture, scale, center, rotation, shift):
        src,xyz,meta,_=capture
        transformed=((xyz-center)/scale)@rotation.T + shift
        pts=vtk.vtkPoints();pts.SetData(numpy_to_vtk(transformed,deep=True))
        poly=vtk.vtkPolyData(); poly.ShallowCopy(src); poly.SetPoints(pts)
        box=np.asarray(poly.GetBounds()).reshape(3,2)
        return poly,box,meta['occt_volume']/scale**3

    def raster(poly,box,pitch,origin):
        low=np.floor((box[:,0]-origin)/pitch).astype(int)-1
        high=np.ceil((box[:,1]-origin)/pitch).astype(int)+1
        extent=np.stack([low,high],axis=1).ravel().tolist()
        stencil=vtk.vtkPolyDataToImageStencil();stencil.SetInputData(poly); stencil.SetOutputOrigin(*origin)
        stencil.SetOutputSpacing(pitch,pitch,pitch);stencil.SetOutputWholeExtent(*extent)
        to_image=vtk.vtkImageStencilToImage();to_image.SetInputConnection(stencil.GetOutputPort())
        to_image.SetOutsideValue(0);to_image.SetInsideValue(1);to_image.SetOutputScalarTypeToUnsignedChar();to_image.Update()
        # VTK stores x as the fastest contiguous dimension.
        arr=vtk_to_numpy(to_image.GetOutput().GetPointData().GetScalars())
        image=arr.reshape((high-low+1)[::-1]).copy()
        return image,low,high

    def evaluate(pstate,tstate,res):
        (ps,pb,pv),(ts,tb,tv)=pstate,tstate
        pitch=float(max(np.ptp(pb,axis=1).max(),np.ptp(tb,axis=1).max())/res)
        origin=np.minimum(pb[:,0],tb[:,0])+pitch*0.371
        a,al,ah=raster(ps,pb,pitch,origin)
        b,bl,bh=raster(ts,tb,pitch,origin)
        low=np.maximum(al,bl);high=np.minimum(ah,bh)
        n_ia=0
        if (high>=low).all():
            def region(off): return tuple(slice(i,j+1) for i,j in zip((low-off)[::-1],(high-off)[::-1]))
            n_ia=int(np.bitwise_and(a[region(al)],b[region(bl)]).sum())
        na,nb=int(a.sum()),int(b.sum())
        denom=na+nb-n_ia
        if not denom:
            raise ValueError('zero occupied voxels for both bodies')
        return dict(iou=n_ia/denom,intersection=n_ia,pred_count=na,truth_count=nb,cell_size=pitch,
                    pred_rel_volume_error=na*pitch**3/pv-1,truth_rel_volume_error=nb*pitch**3/tv-1)

    p,t=capture(pred),capture(truth)
    ident=np.eye(3);zero=np.zeros(3)
    praw,traw=[place(x,1.,zero,ident,zero) for x in (p,t)]
    delta=np.array(t[2]['bbox_center'])-p[2]['bbox_center']
    translated=place(p,1.,zero,ident,delta)
    def normalized(x,rot):
        return place(x,x[2]['inertia_scale'],np.array(x[2]['center_of_mass']),rot,zero)
    normtruth=normalized(t,ident)
    poses={'raw':(praw,traw),'translation':(translated,traw),'scale':(normalized(p,ident),normtruth)}
    # All four rotations are transcribed from the strike-tested worker's compare_shapes().
    for i in range(4):
        if i==0:
            rot=t[3] @ p[3].T
        else:
            j=i-1
            align=1.0-2.0*np.array([j>0,(j+1)%2,j%3<=1],dtype=np.float64)
            rot=t[3]@(align[None,:]*p[3]).T
        poses['axis'+str(i)]=(normalized(p,rot),normtruth)
    result={}
    for res in [160,256]:
        values={name:evaluate(ps,ts,res) for name,(ps,ts) in poses.items()}
        result[str(res)]={'poses':values,'norm':max(x['iou'] for x in values.values()),
                          'winning_pose':max(values,key=lambda name:values[name]['iou'])}
    return dict(pred_mesh=p[2],truth_mesh=t[2],by_resolution=result,vtk_version=vtk.vtkVersion.GetVTKVersion())
