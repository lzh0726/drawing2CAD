import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

import center_probe as c
from camera_symmetry import DIRS


def axes():
    for d in DIRS:
        forward = d/np.linalg.norm(d)
        right = np.cross([0, 0, 1], forward)
        right /= np.linalg.norm(right)
        yield right, np.cross(forward, right), forward


class ProbeTests(unittest.TestCase):
    def test_projection(self):
        xyz = np.array([(x,y,z) for x,y in [(0,0),(8,0),(8,1),(1,1),(1,6),(0,6)] for z in [0,1]])
        p = c.projection_boxes(xyz, axes())
        self.assertAlmostEqual(p[0,0], -2.5/np.sqrt(2))
        self.assertAlmostEqual(p[1,1], 2.5/np.sqrt(6))
        self.assertAlmostEqual(p[1,2], 14/np.sqrt(2))
        np.testing.assert_allclose(p[[7,4,5,6]], p[:4]*[-1,1,1,1], atol=1e-9)
        self.assertAlmostEqual(c.center_error(p, c.projection_boxes(3*xyz+[1,-3,7], axes())), 0.)
        self.assertGreater(c.center_error(p, p[::-1]), 0.)
        self.assertGreater(c.center_error(p, p*[0,0,1,1]), 0.)

    def test_pixels(self):
        data = np.full((256,256,3), 255, dtype=np.uint8)
        data[80:196,10:111] = (168,134,84)
        image = Image.fromarray(data)
        boxes = c.image_boxes([image]*8)
        np.testing.assert_array_equal(boxes, [[-67.5,10,101,116]]*8)
        with self.assertRaises(ValueError):
            c.image_boxes([image]*7)
        with self.assertRaises(ValueError):
            c.image_boxes([Image.new('RGB',(256,256),'white')]*8)
        with self.assertRaises(ValueError):
            c.center_error(boxes, np.zeros_like(boxes))

    def test_private_worker_layout(self):
        worker = (Path(__file__).parent.parent/'zerotocad-renders-100k-fullvit-20261201/cad_runtime/worker.py')
        src = worker.read_text(encoding='utf8')
        modified = c.patch_worker(src)
        compile(modified, '<private worker>', 'exec')
        self.assertEqual(modified.count('if request.get("audit_projection"):'), 2)
        with self.assertRaises(ValueError):
            c.patch_worker(src.replace('def main():','def unknown():'))

    def test_no_unapproved_assets(self):
        row = dict(id='x', step_path='/invalid/x.step', images=['/invalid/x.png']*8)
        with patch.object(Path, 'read_bytes', side_effect=AssertionError):
            with self.assertRaises(ValueError):
                c.probe(row, None)


if __name__ == '__main__':
    unittest.main()
