import xml.etree.ElementTree as ET

import mujoco
from PIL import Image

from ego2skill.reconstruction.scene import mujoco_texture_path


def test_jpeg_texture_is_converted_for_mujoco(tmp_path):
    source = tmp_path / 'source.JPG'
    Image.new('RGB', (8, 8), (50, 100, 150)).save(source, 'JPEG')
    original = source.read_bytes()

    texture = mujoco_texture_path(source, tmp_path / 'output')

    assert source.read_bytes() == original
    assert texture.suffix == '.png'
    with Image.open(texture) as image:
        assert image.format == 'PNG'
        assert image.size == (8, 8)
    root = ET.Element('mujoco')
    assets = ET.SubElement(root, 'asset')
    ET.SubElement(assets, 'texture', name='test', type='2d', file=str(texture))
    mujoco.MjModel.from_xml_string(ET.tostring(root, encoding='unicode'))


def test_png_texture_is_not_changed(tmp_path):
    source = tmp_path / 'source.png'
    Image.new('RGB', (8, 8)).save(source)
    assert mujoco_texture_path(source, tmp_path / 'output') == source.resolve()
