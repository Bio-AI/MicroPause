from memelite.tomtom import tomtom
import h5py
import memelite

print("MEMELITE_IMPORT_OK")
print(f"memelite_file={memelite.__file__}")
print(f"h5py_version={h5py.__version__}")
print(f"tomtom_callable={callable(tomtom)}")
