> [!IMPORTANT]
> **Independent Fork Disclaimer:** This repository (`cook0001/PatcherSupportPkg`) is an **independent, unofficial fork** of upstream [dortania/PatcherSupportPkg](https://github.com/dortania/PatcherSupportPkg).
> This fork and its maintainer (Daniel Cook / `@cook0001`, PatchCraft) are independent and **not affiliated with, endorsed by, sponsored by, or supported by Dortania, Dhinak G, Mykola Grymalyuk, ASentientBot, dosdude1, or Apple Inc.**
>
> - Official upstream repository: [dortania/PatcherSupportPkg](https://github.com/dortania/PatcherSupportPkg)
> - Issues and support for builds from this fork must be filed on [cook0001/PatcherSupportPkg](https://github.com/cook0001/PatcherSupportPkg/issues) or [cook0001/OpenCore-Legacy-Patcher](https://github.com/cook0001/OpenCore-Legacy-Patcher/issues). Do not ask Dortania or upstream channels for support with this fork.

# PatcherSupportPkg (PatchCraft Fork)

Binary payload repository used by [cook0001/OpenCore-Legacy-Patcher](https://github.com/cook0001/OpenCore-Legacy-Patcher) for patching macOS on legacy Intel Macs.

## Fork Differences

- Release artifacts (`Universal-Binaries.dmg`) are signed under the `PatchCraft Software Signing` (`PatchCraft Root CA`) chain for use with [CoreTrustAnchor.kext](https://github.com/cook0001/LegacyMacKexts/tree/main/kexts/CoreTrustAnchor) and `PatchCraftAnchor.kext` with AMFI and Library Validation enabled.
- Includes pre-patched, signed GPU fixes in `Universal-Binaries/` (Tahoe AMD GCN `GCN31001Compat.dylib`, Broadwell `libigc.dylib`, Haswell/Ivy Bridge `libIGIL-Metal.dylib`, Tahoe Vega/Navi driver selectors, Vega IOSurface kext offset fix, and `libAngleMetalCompat.dylib` weakly linked into active `MTLGPUFamilyMac1` Metal drivers for browser ANGLE Metal support).
- Version-controls the clean-room source and hardware verification tests for `GCN31001Compat.dylib` under [`src/GCN31001Compat/`](src/GCN31001Compat/), `KeplerAIRFix` under [`src/KeplerAIRFix/`](src/KeplerAIRFix/), and `libMetal3Compat.dylib` under [`src/Metal3Compat/`](src/Metal3Compat/). Source for `libAngleMetalCompat.dylib` is maintained in [cook0001/LegacyMacKexts](https://github.com/cook0001/LegacyMacKexts/tree/main/kexts/AngleMetalFixup).

## Acknowledgments

- `@OKonnel`: NVIDIA Kepler (`iMac14,2`, GTX 780M, macOS `26.7.5`) hardware testing and benchmarking for `KeplerAIRFix` and `libAngleMetalCompat.dylib`.
- Sergio Vagni (`@Giovagni`, [chrome-oclp-gpu-fix](https://github.com/Giovagni/chrome-oclp-gpu-fix), MIT): Haswell (`MacBookPro11,1`, Iris 5100) `libAngleMetalCompat.dylib` shader/compiler diagnosis and hardware verification.

## Licensing & Notices

- Upstream binary payloads and build scripts remain copyright their respective authors (see [LICENSE.txt](LICENSE.txt) and [NOTICE](NOTICE)).
- Original fork additions authored by Daniel Cook (`cook0001`) are licensed under the BSD 3-Clause License (see [LICENSE.txt](LICENSE.txt)).
- Trademark and non-affiliation terms are documented in [TRADEMARKS.md](TRADEMARKS.md).
- Upstream project documentation: [dortania/OpenCore-Legacy-Patcher](https://github.com/dortania/OpenCore-Legacy-Patcher/blob/main/README.md).
