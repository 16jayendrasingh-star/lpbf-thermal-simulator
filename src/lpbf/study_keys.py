"""Compatibility for archived numerical records across the 4.0.0 metadata change.

Keys cover complete input digests. Each alias applies to one reviewed set
of files. Any other edit produces a new key. See docs/v4-release.md.
"""

_ALIASES = {
    # lpbf.printability
    "47df2d8811ac51f3edc0f93e7e10871425922fe0cf1c676e57b20102bd00d45b": "75c1e55f23c6ee7e964d5c05e444303598e6aa729b8b0edf6815d3879e3bb98b",
    # lpbf.ti64_study
    "3bca8fab3ed5b8f173000d9d0371e66c761d8bd72a16a96f816024dc6564a42d": "47bd7a2177ad9288029c789678eaba3718420e0d080f1327a096ab6d21140008",
    # lpbf.stage3_study
    "3cf7949271931e80a0907f8e13091ea070f67f89c528b8dc4aa716b7bf1b4881": "45d558ccc3ebebf2816760e0d6e2bd466dab1de03e8f4926ca3d6950d1009190",
    # lpbf.sharp_study
    "5cb90733f48877a5a4b4a0eb3982039e4590b241bde06052c1ea684e292cb9c6": "8f1ae697e079528157f50d8ad318c6d521114b180d5f7a4854cf4248beaae7c2",
    # lpbf.layer_study
    "53626b1ed8b0dfa576754241bcdf7b6041e8d884bcf6d146daafc732ca4457f8": "36f3addaa6af58c48631fa57e41ffd8f0f464d995418227deb4441a7a7bc5ea6",
    # lpbf.studies.flow
    "08090570e5d6b35ef52460b51c29053d2145f9de7520b2571e6cacd6e5e215e9": "c835ed35f68c1ad0785de468242880d1a00a222c82621129f53f2f3632eb378b",
}


def archive_key(current: str) -> str:
    return _ALIASES.get(current, current)
