import os

pkg_dir = os.path.dirname(os.path.abspath(__file__))
xml_directory = os.path.join(pkg_dir, "xml_models")
if not os.path.exists(xml_directory):
    os.mkdir(xml_directory)
__all__ =["xml_directory", "pkg_dir"]
