from __future__ import annotations
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile, ZIP_STORED, ZIP_DEFLATED
from tools import fetch_val

class ArchiveRanges(unittest.TestCase):
    def archive(self) -> tuple[bytes,list]:
        file=BytesIO()
        with ZipFile(file,'w') as archive:
            archive.writestr('100k/val/a.jpg',b'one',compress_type=ZIP_STORED)
            archive.writestr('100k/val/b.jpg',b'two',compress_type=ZIP_DEFLATED)
        with ZipFile(file) as archive: infos=archive.infolist()
        return file.getvalue(),infos

    def test_exact_members_and_crc(self) -> None:
        raw,infos=self.archive()
        with TemporaryDirectory() as tmp,patch.object(fetch_val,'OUT',Path(tmp)),patch.object(fetch_val,'block',side_effect=lambda a,b: raw[a:b]):
            self.assertEqual(set(fetch_val.fetch(infos)),{'a.jpg','b.jpg'})
            self.assertEqual((Path(tmp)/'b.jpg').read_bytes(),b'two')

    def test_reject_tampered_member(self) -> None:
        raw,infos=self.archive()
        with TemporaryDirectory() as tmp,patch.object(fetch_val,'OUT',Path(tmp)),patch.object(fetch_val,'block',return_value=raw.replace(b'one',b'bad',1)):
            with self.assertRaises(ValueError):fetch_val.fetch(infos)

    def test_range_validation(self) -> None:
        for a,b in ((-1,4),(2,2),(4,1),(0,fetch_val.SIZE+1)):
            with self.assertRaises(ValueError):fetch_val.block(a,b)
