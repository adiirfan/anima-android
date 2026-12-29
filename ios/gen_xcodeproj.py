#!/usr/bin/env python3
"""Generates Anima.xcodeproj, Info.plist, entitlements, and opaque 1024x1024 Asset Catalog."""
import hashlib
import json
import os
import plistlib
import shutil
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent
ANIMA_DIR = ROOT / "Anima"
RES_DIR = ANIMA_DIR / "Resources"
ASSETS_DIR = RES_DIR / "Assets.xcassets"
TESTS_DIR = ROOT / "AnimaTests"
TESTS_RES = TESTS_DIR / "Resources"
XCODEPROJ = ROOT / "Anima.xcodeproj"

ANDROID_ICONS = REPO / "app/src/main/res/drawable-nodpi"
ANDROID_FONT = REPO / "app/src/main/res/font/plus_jakarta_sans.ttf"
ANDROID_OFL = REPO / "app/src/main/assets/licences/PlusJakartaSans-OFL.txt"


def uid(tag: str) -> str:
    return hashlib.sha256(f"anima-ios::{tag}".encode()).hexdigest()[:24].upper()


def write_icon_assets():
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    (ASSETS_DIR / "Contents.json").write_text(
        json.dumps({"info": {"author": "xcode", "version": 1}}, indent=2) + "\n"
    )
    (ASSETS_DIR / "AccentColor.colorset").mkdir(exist_ok=True)
    (ASSETS_DIR / "AccentColor.colorset/Contents.json").write_text(
        json.dumps(
            {
                "colors": [
                    {
                        "color": {
                            "color-space": "srgb",
                            "components": {"alpha": "1.000", "blue": "0.859", "green": "0.357", "red": "0.231"},
                        },
                        "idiom": "universal",
                    }
                ],
                "info": {"author": "xcode", "version": 1},
            },
            indent=2,
        )
        + "\n"
    )

    mapping = [
        ("icon_silver.png", "AppIcon", "PreviewIconSilver"),
        ("icon_pink.png", "IconPink", "PreviewIconPink"),
        ("icon_black.png", "IconBlack", "PreviewIconBlack"),
        ("icon_blonde.png", "IconBlonde", "PreviewIconBlonde"),
    ]
    for src_name, iconset_name, preview_name in mapping:
        src = ANDROID_ICONS / src_name
        img = Image.open(src).convert("RGB")
        big = img.resize((1024, 1024), Image.Resampling.LANCZOS)

        iset = ASSETS_DIR / f"{iconset_name}.appiconset"
        iset.mkdir(exist_ok=True)
        out_png = iset / "icon-1024.png"
        big.save(out_png, format="PNG")
        (iset / "Contents.json").write_text(
            json.dumps(
                {
                    "images": [
                        {
                            "filename": "icon-1024.png",
                            "idiom": "universal",
                            "platform": "ios",
                            "size": "1024x1024",
                        }
                    ],
                    "info": {"author": "xcode", "version": 1},
                },
                indent=2,
            )
            + "\n"
        )

        pset = ASSETS_DIR / f"{preview_name}.imageset"
        pset.mkdir(exist_ok=True)
        prev = img.resize((180, 180), Image.Resampling.LANCZOS)
        prev.save(pset / "preview.png", format="PNG")
        (pset / "Contents.json").write_text(
            json.dumps(
                {
                    "images": [{"filename": "preview.png", "idiom": "universal", "scale": "1x"}],
                    "info": {"author": "xcode", "version": 1},
                },
                indent=2,
            )
            + "\n"
        )

    RES_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copy2(ANDROID_FONT, RES_DIR / "plus_jakarta_sans.ttf")
    shutil.copy2(ANDROID_OFL, RES_DIR / "PlusJakartaSans-OFL.txt")


def write_plists():
    info = {
        "CFBundleDevelopmentRegion": "en",
        "CFBundleDisplayName": "Anima",
        "CFBundleExecutable": "$(EXECUTABLE_NAME)",
        "CFBundleIdentifier": "$(PRODUCT_BUNDLE_IDENTIFIER)",
        "CFBundleInfoDictionaryVersion": "6.0",
        "CFBundleName": "$(PRODUCT_NAME)",
        "CFBundlePackageType": "APPL",
        "CFBundleShortVersionString": "1.0.0",
        "CFBundleVersion": "1",
        "LSRequiresIPhoneOS": True,
        "UIApplicationSceneManifest": {
            "UIApplicationSupportsMultipleScenes": False,
            "UISceneConfigurations": {},
        },
        "UILaunchScreen": {},
        "UIAppFonts": ["plus_jakarta_sans.ttf"],
        "UIFileSharingEnabled": True,
        "LSSupportsOpeningDocumentsInPlace": True,
        "NSAppTransportSecurity": {"NSAllowsLocalNetworking": True},
        "NSLocalNetworkUsageDescription": "Anima optionally transfers local models over your local network during development.",
        "NSPhotoLibraryAddUsageDescription": "Anima saves generated pictures and clips to your photo library when you ask it to.",
        "NSPhotoLibraryUsageDescription": "Anima lets you choose pictures from your photo library for editing, animation, and chat.",
        "UISupportedInterfaceOrientations": [
            "UIInterfaceOrientationPortrait",
            "UIInterfaceOrientationLandscapeLeft",
            "UIInterfaceOrientationLandscapeRight",
        ],
        "UISupportedInterfaceOrientations~ipad": [
            "UIInterfaceOrientationPortrait",
            "UIInterfaceOrientationPortraitUpsideDown",
            "UIInterfaceOrientationLandscapeLeft",
            "UIInterfaceOrientationLandscapeRight",
        ],
        "CFBundleIcons": {
            "CFBundlePrimaryIcon": {
                "CFBundleIconFiles": ["AppIcon"],
                "CFBundleIconName": "AppIcon",
            },
            "CFBundleAlternateIcons": {
                name: {
                    "CFBundleIconFiles": [name],
                    "CFBundleIconName": name,
                    "UIPrerenderedIcon": True,
                }
                for name in ("IconPink", "IconBlack", "IconBlonde")
            },
        },
        "CFBundleIcons~ipad": {
            "CFBundlePrimaryIcon": {
                "CFBundleIconFiles": ["AppIcon"],
                "CFBundleIconName": "AppIcon",
            },
            "CFBundleAlternateIcons": {
                name: {
                    "CFBundleIconFiles": [name],
                    "CFBundleIconName": name,
                    "UIPrerenderedIcon": True,
                }
                for name in ("IconPink", "IconBlack", "IconBlonde")
            },
        },
    }
    with open(ANIMA_DIR / "Info.plist", "wb") as f:
        plistlib.dump(info, f)

    with open(ANIMA_DIR / "Anima.entitlements", "wb") as f:
        plistlib.dump({}, f)

    with open(ANIMA_DIR / "AnimaRelease.entitlements", "wb") as f:
        plistlib.dump(
            {
                "com.apple.developer.kernel.increased-memory-limit": True,
                "com.apple.developer.kernel.extended-virtual-addressing": True,
            },
            f,
        )

    test_info = {
        "CFBundleDevelopmentRegion": "en",
        "CFBundleExecutable": "$(EXECUTABLE_NAME)",
        "CFBundleIdentifier": "$(PRODUCT_BUNDLE_IDENTIFIER)",
        "CFBundleInfoDictionaryVersion": "6.0",
        "CFBundleName": "$(PRODUCT_NAME)",
        "CFBundlePackageType": "BNDL",
        "CFBundleShortVersionString": "1.0.0",
        "CFBundleVersion": "1",
    }
    with open(TESTS_DIR / "Info.plist", "wb") as f:
        plistlib.dump(test_info, f)


def pbx_str(s: str) -> str:
    if s and all(c.isalnum() or c in "._/" for c in s):
        return s
    return '"' + s.replace("\\", "\\\\").replace('"', '\\"') + '"'


def write_pbxproj():
    app_sources = sorted(str(p.relative_to(ROOT)) for p in ANIMA_DIR.rglob("*.swift"))
    app_resources = [
        "Anima/Resources/Assets.xcassets",
        "Anima/Resources/plus_jakarta_sans.ttf",
        "Anima/Resources/PlusJakartaSans-OFL.txt",
    ]
    test_sources = sorted(str(p.relative_to(ROOT)) for p in TESTS_DIR.rglob("*.swift"))
    test_resources = sorted(
        {str(p.relative_to(ROOT)) for p in TESTS_RES.iterdir() if p.is_file()}
        | {"AnimaTests/Resources/qwen_tokenizer.json", "AnimaTests/Resources/t5_tokenizer.json"}
    )

    lines = [
        "// !$*UTF8*$!",
        "{",
        "\tarchiveVersion = 1;",
        "\tclasses = {};",
        "\tobjectVersion = 56;",
        "\tobjects = {",
    ]

    # Build files & file refs
    build_files = []
    file_refs = []
    app_src_bf, app_res_bf, test_src_bf, test_res_bf = [], [], [], []
    app_file_refs, test_file_refs = [], []

    def add_file(rel: str, ftype: str, group_list: list, bf_list: list | None = None, bf_tag: str = ""):
        fid = uid(f"fref:{rel}")
        file_refs.append(
            f"\t\t{fid} /* {Path(rel).name} */ = {{isa = PBXFileReference; lastKnownFileType = {ftype}; "
            f"path = {pbx_str(rel)}; sourceTree = SOURCE_ROOT; }};"
        )
        group_list.append(fid)
        if bf_list is not None:
            bid = uid(f"bf:{bf_tag}:{rel}")
            build_files.append(
                f"\t\t{bid} /* {Path(rel).name} */ = {{isa = PBXBuildFile; fileRef = {fid} /* {Path(rel).name} */; }};"
            )
            bf_list.append(bid)
        return fid

    for s in app_sources:
        add_file(s, "sourcecode.swift", app_file_refs, app_src_bf, "app")
    add_file("Anima/Resources/Assets.xcassets", "folder.assetcatalog", app_file_refs, app_res_bf, "app")
    add_file("Anima/Resources/plus_jakarta_sans.ttf", "file", app_file_refs, app_res_bf, "app")
    add_file("Anima/Resources/PlusJakartaSans-OFL.txt", "text", app_file_refs, app_res_bf, "app")
    add_file("Anima/Info.plist", "text.plist.xml", app_file_refs)
    add_file("Anima/Anima.entitlements", "text.plist.entitlements", app_file_refs)
    add_file("Anima/AnimaRelease.entitlements", "text.plist.entitlements", app_file_refs)

    for s in test_sources:
        add_file(s, "sourcecode.swift", test_file_refs, test_src_bf, "test")
    for r in test_resources:
        ft = "text.json" if r.endswith(".json") else "file"
        add_file(r, ft, test_file_refs, test_res_bf, "test")
    add_file("AnimaTests/Info.plist", "text.plist.xml", test_file_refs)

    app_prod = uid("prod:Anima.app")
    test_prod = uid("prod:AnimaTests.xctest")
    file_refs.append(
        f"\t\t{app_prod} /* Anima.app */ = {{isa = PBXFileReference; explicitFileType = wrapper.application; "
        f"includeInIndex = 0; path = Anima.app; sourceTree = BUILT_PRODUCTS_DIR; }};"
    )
    file_refs.append(
        f"\t\t{test_prod} /* AnimaTests.xctest */ = {{isa = PBXFileReference; explicitFileType = wrapper.cfbundle; "
        f"includeInIndex = 0; path = AnimaTests.xctest; sourceTree = BUILT_PRODUCTS_DIR; }};"
    )

    # Local Swift Package product dependency
    pkg_ref = uid("pkg:AnimaMetal")
    pkg_prod_app = uid("pkgprod:app:AnimaMetal")
    pkg_bf_app = uid("bf:pkg:app:AnimaMetal")
    pkg_prod_test = uid("pkgprod:test:AnimaMetal")
    pkg_bf_test = uid("bf:pkg:test:AnimaMetal")

    build_files.append(
        f"\t\t{pkg_bf_app} /* AnimaMetal in Frameworks */ = {{isa = PBXBuildFile; productRef = {pkg_prod_app} /* AnimaMetal */; }};"
    )
    build_files.append(
        f"\t\t{pkg_bf_test} /* AnimaMetal in Frameworks */ = {{isa = PBXBuildFile; productRef = {pkg_prod_test} /* AnimaMetal */; }};"
    )

    lines.append("\n/* Begin PBXBuildFile section */")
    lines.extend(sorted(build_files))
    lines.append("/* End PBXBuildFile section */\n")

    lines.append("/* Begin PBXContainerItemProxy section */")
    proxy_id = uid("proxy:Anima")
    app_target = uid("target:Anima")
    proj_id = uid("project:Anima")
    lines.append(
        f"\t\t{proxy_id} /* PBXContainerItemProxy */ = {{\n"
        f"\t\t\tisa = PBXContainerItemProxy;\n"
        f"\t\t\tcontainerPortal = {proj_id} /* Project object */;\n"
        f"\t\t\tproxyType = 1;\n"
        f"\t\t\tremoteGlobalIDString = {app_target};\n"
        f"\t\t\tremoteInfo = Anima;\n"
        f"\t\t}};"
    )
    lines.append("/* End PBXContainerItemProxy section */\n")

    lines.append("/* Begin PBXFileReference section */")
    lines.extend(sorted(file_refs))
    lines.append("/* End PBXFileReference section */\n")

    # Frameworks phases
    app_fw = uid("phase:fw:app")
    test_fw = uid("phase:fw:test")
    lines.append("/* Begin PBXFrameworksBuildPhase section */")
    lines.append(
        f"\t\t{app_fw} /* Frameworks */ = {{\n\t\t\tisa = PBXFrameworksBuildPhase;\n\t\t\tbuildActionMask = 2147483647;\n"
        f"\t\t\tfiles = (\n\t\t\t\t{pkg_bf_app} /* AnimaMetal in Frameworks */,\n\t\t\t);\n\t\t\trunOnlyForDeploymentPostprocessing = 0;\n\t\t}};"
    )
    lines.append(
        f"\t\t{test_fw} /* Frameworks */ = {{\n\t\t\tisa = PBXFrameworksBuildPhase;\n\t\t\tbuildActionMask = 2147483647;\n"
        f"\t\t\tfiles = (\n\t\t\t\t{pkg_bf_test} /* AnimaMetal in Frameworks */,\n\t\t\t);\n\t\t\trunOnlyForDeploymentPostprocessing = 0;\n\t\t}};"
    )
    lines.append("/* End PBXFrameworksBuildPhase section */\n")

    # Groups
    main_grp = uid("grp:main")
    app_grp = uid("grp:app")
    test_grp = uid("grp:test")
    prod_grp = uid("grp:products")
    lines.append("/* Begin PBXGroup section */")
    lines.append(
        f"\t\t{main_grp} = {{\n\t\t\tisa = PBXGroup;\n\t\t\tchildren = (\n"
        f"\t\t\t\t{app_grp} /* Anima */,\n\t\t\t\t{test_grp} /* AnimaTests */,\n\t\t\t\t{prod_grp} /* Products */,\n"
        f"\t\t\t);\n\t\t\tsourceTree = \"<group>\";\n\t\t}};"
    )
    lines.append(
        f"\t\t{app_grp} /* Anima */ = {{\n\t\t\tisa = PBXGroup;\n\t\t\tchildren = (\n"
        + "".join(f"\t\t\t\t{i},\n" for i in app_file_refs)
        + "\t\t\t);\n\t\t\tname = Anima;\n\t\t\tsourceTree = \"<group>\";\n\t\t};"
    )
    lines.append(
        f"\t\t{test_grp} /* AnimaTests */ = {{\n\t\t\tisa = PBXGroup;\n\t\t\tchildren = (\n"
        + "".join(f"\t\t\t\t{i},\n" for i in test_file_refs)
        + "\t\t\t);\n\t\t\tname = AnimaTests;\n\t\t\tsourceTree = \"<group>\";\n\t\t};"
    )
    lines.append(
        f"\t\t{prod_grp} /* Products */ = {{\n\t\t\tisa = PBXGroup;\n\t\t\tchildren = (\n"
        f"\t\t\t\t{app_prod} /* Anima.app */,\n\t\t\t\t{test_prod} /* AnimaTests.xctest */,\n"
        f"\t\t\t);\n\t\t\tname = Products;\n\t\t\tsourceTree = \"<group>\";\n\t\t}};"
    )
    lines.append("/* End PBXGroup section */\n")

    # Targets
    app_src_ph = uid("phase:src:app")
    app_res_ph = uid("phase:res:app")
    app_cfg_list = uid("cfglist:app")
    test_target = uid("target:AnimaTests")
    test_src_ph = uid("phase:src:test")
    test_res_ph = uid("phase:res:test")
    test_cfg_list = uid("cfglist:test")
    test_dep = uid("dep:Anima")

    lines.append("/* Begin PBXNativeTarget section */")
    lines.append(
        f"\t\t{app_target} /* Anima */ = {{\n"
        f"\t\t\tisa = PBXNativeTarget;\n"
        f"\t\t\tbuildConfigurationList = {app_cfg_list} /* Build configuration list for PBXNativeTarget \"Anima\" */;\n"
        f"\t\t\tbuildPhases = (\n\t\t\t\t{app_src_ph} /* Sources */,\n\t\t\t\t{app_fw} /* Frameworks */,\n\t\t\t\t{app_res_ph} /* Resources */,\n\t\t\t);\n"
        f"\t\t\tbuildRules = ();\n\t\t\tdependencies = ();\n"
        f"\t\t\tname = Anima;\n"
        f"\t\t\tpackageProductDependencies = (\n\t\t\t\t{pkg_prod_app} /* AnimaMetal */,\n\t\t\t);\n"
        f"\t\t\tproductName = Anima;\n"
        f"\t\t\tproductReference = {app_prod} /* Anima.app */;\n"
        f"\t\t\tproductType = \"com.apple.product-type.application\";\n"
        f"\t\t}};"
    )
    lines.append(
        f"\t\t{test_target} /* AnimaTests */ = {{\n"
        f"\t\t\tisa = PBXNativeTarget;\n"
        f"\t\t\tbuildConfigurationList = {test_cfg_list} /* Build configuration list for PBXNativeTarget \"AnimaTests\" */;\n"
        f"\t\t\tbuildPhases = (\n\t\t\t\t{test_src_ph} /* Sources */,\n\t\t\t\t{test_fw} /* Frameworks */,\n\t\t\t\t{test_res_ph} /* Resources */,\n\t\t\t);\n"
        f"\t\t\tbuildRules = ();\n"
        f"\t\t\tdependencies = (\n\t\t\t\t{test_dep} /* PBXTargetDependency */,\n\t\t\t);\n"
        f"\t\t\tname = AnimaTests;\n"
        f"\t\t\tpackageProductDependencies = (\n\t\t\t\t{pkg_prod_test} /* AnimaMetal */,\n\t\t\t);\n"
        f"\t\t\tproductName = AnimaTests;\n"
        f"\t\t\tproductReference = {test_prod} /* AnimaTests.xctest */;\n"
        f"\t\t\tproductType = \"com.apple.product-type.bundle.unit-test\";\n"
        f"\t\t}};"
    )
    lines.append("/* End PBXNativeTarget section */\n")

    proj_cfg_list = uid("cfglist:project")
    lines.append("/* Begin PBXProject section */")
    lines.append(
        f"\t\t{proj_id} /* Project object */ = {{\n"
        f"\t\t\tisa = PBXProject;\n"
        f"\t\t\tattributes = {{\n"
        f"\t\t\t\tBuildIndependentTargetsInParallel = 1;\n"
        f"\t\t\t\tLastUpgradeCheck = 2600;\n"
        f"\t\t\t\tTargetAttributes = {{\n"
        f"\t\t\t\t\t{test_target} = {{\n\t\t\t\t\t\tTestTargetID = {app_target};\n\t\t\t\t\t}};\n"
        f"\t\t\t\t}};\n"
        f"\t\t\t}};\n"
        f"\t\t\tbuildConfigurationList = {proj_cfg_list};\n"
        f"\t\t\tcompatibilityVersion = \"Xcode 14.0\";\n"
        f"\t\t\tdevelopmentRegion = en;\n"
        f"\t\t\thasScannedForEncodings = 0;\n"
        f"\t\t\tknownRegions = (en, Base);\n"
        f"\t\t\tmainGroup = {main_grp};\n"
        f"\t\t\tpackageReferences = (\n\t\t\t\t{pkg_ref} /* XCLocalSwiftPackageReference \".\" */,\n\t\t\t);\n"
        f"\t\t\tproductRefGroup = {prod_grp} /* Products */;\n"
        f"\t\t\tprojectDirPath = \"\";\n"
        f"\t\t\tprojectRoot = \"\";\n"
        f"\t\t\ttargets = (\n\t\t\t\t{app_target} /* Anima */,\n\t\t\t\t{test_target} /* AnimaTests */,\n\t\t\t);\n"
        f"\t\t}};"
    )
    lines.append("/* End PBXProject section */\n")

    lines.append("/* Begin PBXResourcesBuildPhase section */")
    for pid, bfs in ((app_res_ph, app_res_bf), (test_res_ph, test_res_bf)):
        lines.append(
            f"\t\t{pid} /* Resources */ = {{\n\t\t\tisa = PBXResourcesBuildPhase;\n\t\t\tbuildActionMask = 2147483647;\n"
            f"\t\t\tfiles = (\n" + "".join(f"\t\t\t\t{b},\n" for b in bfs) + "\t\t\t);\n\t\t\trunOnlyForDeploymentPostprocessing = 0;\n\t\t};"
        )
    lines.append("/* End PBXResourcesBuildPhase section */\n")

    lines.append("/* Begin PBXSourcesBuildPhase section */")
    for pid, bfs in ((app_src_ph, app_src_bf), (test_src_ph, test_src_bf)):
        lines.append(
            f"\t\t{pid} /* Sources */ = {{\n\t\t\tisa = PBXSourcesBuildPhase;\n\t\t\tbuildActionMask = 2147483647;\n"
            f"\t\t\tfiles = (\n" + "".join(f"\t\t\t\t{b},\n" for b in bfs) + "\t\t\t);\n\t\t\trunOnlyForDeploymentPostprocessing = 0;\n\t\t};"
        )
    lines.append("/* End PBXSourcesBuildPhase section */\n")

    lines.append("/* Begin PBXTargetDependency section */")
    lines.append(
        f"\t\t{test_dep} /* PBXTargetDependency */ = {{\n\t\t\tisa = PBXTargetDependency;\n"
        f"\t\t\ttarget = {app_target} /* Anima */;\n\t\t\ttargetProxy = {proxy_id} /* PBXContainerItemProxy */;\n\t\t}};"
    )
    lines.append("/* End PBXTargetDependency section */\n")

    # Build configurations
    def cfg_block(cid: str, name: str, settings: dict) -> str:
        s = "\n".join(f"\t\t\t\t{k} = {pbx_str(str(v)) if not str(v).startswith('(') else v};" for k, v in settings.items())
        return f"\t\t{cid} /* {name} */ = {{\n\t\t\tisa = XCBuildConfiguration;\n\t\t\tbuildSettings = {{\n{s}\n\t\t\t}};\n\t\t\tname = {name};\n\t\t}};"

    proj_common = {
        "ALWAYS_SEARCH_USER_PATHS": "NO",
        "CLANG_CXX_LANGUAGE_STANDARD": "gnu++20",
        "CLANG_ENABLE_MODULES": "YES",
        "CLANG_ENABLE_OBJC_ARC": "YES",
        "IPHONEOS_DEPLOYMENT_TARGET": "18.0",
        "SDKROOT": "iphoneos",
        "SWIFT_VERSION": "6.0",
        "SWIFT_STRICT_CONCURRENCY": "minimal",
        "ARCHS": "arm64",
    }
    proj_dbg = {**proj_common, "DEBUG_INFORMATION_FORMAT": "dwarf", "ENABLE_TESTABILITY": "YES", "GCC_OPTIMIZATION_LEVEL": "0", "SWIFT_OPTIMIZATION_LEVEL": "-Onone", "SWIFT_ACTIVE_COMPILATION_CONDITIONS": "DEBUG"}
    proj_rel = {**proj_common, "DEBUG_INFORMATION_FORMAT": "dwarf-with-dsym", "ENABLE_NS_ASSERTIONS": "NO", "SWIFT_OPTIMIZATION_LEVEL": "-O"}

    app_common = {
        "ASSETCATALOG_COMPILER_APPICON_NAME": "AppIcon",
        "ASSETCATALOG_COMPILER_INCLUDE_ALL_APPICON_ASSETS": "YES",
        "ASSETCATALOG_COMPILER_GLOBAL_ACCENT_COLOR_NAME": "AccentColor",
        "CODE_SIGN_STYLE": "Manual",
        "DEVELOPMENT_TEAM": "",
        "CURRENT_PROJECT_VERSION": "1",
        "GENERATE_INFOPLIST_FILE": "NO",
        "INFOPLIST_FILE": "Anima/Info.plist",
        "LD_RUNPATH_SEARCH_PATHS": "(\"$(inherited)\", \"@executable_path/Frameworks\")",
        "MARKETING_VERSION": "1.0.0",
        "OTHER_LDFLAGS": "(\"-lc++\", \"-ObjC\")",
        "PRODUCT_BUNDLE_IDENTIFIER": "app.anima.ios",
        "PRODUCT_NAME": "$(TARGET_NAME)",
        "TARGETED_DEVICE_FAMILY": "1,2",
        "ENABLE_USER_SCRIPT_SANDBOXING": "NO",
    }
    app_dbg = {**app_common, "CODE_SIGN_ENTITLEMENTS": "Anima/Anima.entitlements"}
    app_rel = {**app_common, "CODE_SIGN_ENTITLEMENTS": "Anima/AnimaRelease.entitlements"}
    test_common = {
        "BUNDLE_LOADER": "$(TEST_HOST)",
        "DEVELOPMENT_TEAM": "",
        "GENERATE_INFOPLIST_FILE": "NO",
        "INFOPLIST_FILE": "AnimaTests/Info.plist",
        "LD_RUNPATH_SEARCH_PATHS": "(\"$(inherited)\", \"@executable_path/Frameworks\", \"@loader_path/Frameworks\")",
        "PRODUCT_BUNDLE_IDENTIFIER": "app.anima.ios.tests",
        "PRODUCT_NAME": "$(TARGET_NAME)",
        "TARGETED_DEVICE_FAMILY": "1,2",
        "TEST_HOST": "$(BUILT_PRODUCTS_DIR)/Anima.app/$(BUNDLE_EXECUTABLE_FOLDER_PATH)/Anima",
        "ENABLE_USER_SCRIPT_SANDBOXING": "NO",
    }

    p_d, p_r = uid("cfg:proj:dbg"), uid("cfg:proj:rel")
    a_d, a_r = uid("cfg:app:dbg"), uid("cfg:app:rel")
    t_d, t_r = uid("cfg:test:dbg"), uid("cfg:test:rel")

    lines.append("/* Begin XCBuildConfiguration section */")
    lines.append(cfg_block(p_d, "Debug", proj_dbg))
    lines.append(cfg_block(p_r, "Release", proj_rel))
    lines.append(cfg_block(a_d, "Debug", app_dbg))
    lines.append(cfg_block(a_r, "Release", app_rel))
    lines.append(cfg_block(t_d, "Debug", test_common))
    lines.append(cfg_block(t_r, "Release", test_common))
    lines.append("/* End XCBuildConfiguration section */\n")

    lines.append("/* Begin XCConfigurationList section */")
    for clid, d, r, label in (
        (proj_cfg_list, p_d, p_r, "Build configuration list for PBXProject \"Anima\""),
        (app_cfg_list, a_d, a_r, "Build configuration list for PBXNativeTarget \"Anima\""),
        (test_cfg_list, t_d, t_r, "Build configuration list for PBXNativeTarget \"AnimaTests\""),
    ):
        lines.append(
            f"\t\t{clid} /* {label} */ = {{\n\t\t\tisa = XCConfigurationList;\n\t\t\tbuildConfigurations = (\n"
            f"\t\t\t\t{d} /* Debug */,\n\t\t\t\t{r} /* Release */,\n\t\t\t);\n"
            f"\t\t\tdefaultConfigurationIsVisible = 0;\n\t\t\tdefaultConfigurationName = Release;\n\t\t}};"
        )
    lines.append("/* End XCConfigurationList section */\n")

    lines.append("/* Begin XCLocalSwiftPackageReference section */")
    lines.append(
        f"\t\t{pkg_ref} /* XCLocalSwiftPackageReference \".\" */ = {{\n"
        f"\t\t\tisa = XCLocalSwiftPackageReference;\n"
        f"\t\t\trelativePath = .;\n"
        f"\t\t}};"
    )
    lines.append("/* End XCLocalSwiftPackageReference section */\n")

    lines.append("/* Begin XCSwiftPackageProductDependency section */")
    lines.append(
        f"\t\t{pkg_prod_app} /* AnimaMetal */ = {{\n\t\t\tisa = XCSwiftPackageProductDependency;\n"
        f"\t\t\tpackage = {pkg_ref} /* XCLocalSwiftPackageReference \".\" */;\n\t\t\tproductName = AnimaMetal;\n\t\t}};"
    )
    lines.append(
        f"\t\t{pkg_prod_test} /* AnimaMetal */ = {{\n\t\t\tisa = XCSwiftPackageProductDependency;\n"
        f"\t\t\tpackage = {pkg_ref} /* XCLocalSwiftPackageReference \".\" */;\n\t\t\tproductName = AnimaMetal;\n\t\t}};"
    )
    lines.append("/* End XCSwiftPackageProductDependency section */\n")

    lines.append("\t};")
    lines.append(f"\trootObject = {proj_id} /* Project object */;")
    lines.append("}")

    XCODEPROJ.mkdir(parents=True, exist_ok=True)
    (XCODEPROJ / "project.pbxproj").write_text("\n".join(lines) + "\n")

    # Shared scheme so `xcodebuild -scheme Anima` always works cleanly
    schemes_dir = XCODEPROJ / "xcshareddata/xcschemes"
    schemes_dir.mkdir(parents=True, exist_ok=True)
    scheme_xml = f"""<?xml version="1.0" encoding="UTF-8"?>
<Scheme LastUpgradeVersion = "2600" version = "1.7">
   <BuildAction parallelizeBuildables = "YES" buildImplicitDependencies = "YES">
      <BuildActionEntries>
         <BuildActionEntry buildForTesting = "YES" buildForRunning = "YES" buildForProfiling = "YES" buildForArchiving = "YES" buildForAnalyzing = "YES">
            <BuildableReference BuildableIdentifier = "primary" BlueprintIdentifier = "{app_target}" BuildableName = "Anima.app" BlueprintName = "Anima" ReferencedContainer = "container:Anima.xcodeproj"/>
         </BuildActionEntry>
      </BuildActionEntries>
   </BuildAction>
   <TestAction buildConfiguration = "Debug" selectedDebuggerIdentifier = "Xcode.DebuggerFoundation.Debugger.LLDB" selectedLauncherIdentifier = "Xcode.DebuggerFoundation.Launcher.LLDB" shouldUseLaunchSchemeArgsEnv = "YES">
      <Testables>
         <TestableReference skipped = "NO">
            <BuildableReference BuildableIdentifier = "primary" BlueprintIdentifier = "{test_target}" BuildableName = "AnimaTests.xctest" BlueprintName = "AnimaTests" ReferencedContainer = "container:Anima.xcodeproj"/>
         </TestableReference>
      </Testables>
   </TestAction>
   <LaunchAction buildConfiguration = "Debug" selectedDebuggerIdentifier = "Xcode.DebuggerFoundation.Debugger.LLDB" selectedLauncherIdentifier = "Xcode.DebuggerFoundation.Launcher.LLDB" launchStyle = "0" useCustomWorkingDirectory = "NO" ignoresPersistentStateOnLaunch = "NO" debugDocumentVersioning = "YES" debugServiceExtension = "internal" allowLocationSimulation = "YES">
      <BuildableProductRunnable runnableDebuggingMode = "0">
         <BuildableReference BuildableIdentifier = "primary" BlueprintIdentifier = "{app_target}" BuildableName = "Anima.app" BlueprintName = "Anima" ReferencedContainer = "container:Anima.xcodeproj"/>
      </BuildableProductRunnable>
   </LaunchAction>
   <ArchiveAction buildConfiguration = "Release" revealArchiveInOrganizer = "YES"/>
</Scheme>
"""
    (schemes_dir / "Anima.xcscheme").write_text(scheme_xml)


def main():
    write_icon_assets()
    write_plists()
    write_pbxproj()
    print(f"Generated {XCODEPROJ} and assets under {ASSETS_DIR}")


if __name__ == "__main__":
    main()
