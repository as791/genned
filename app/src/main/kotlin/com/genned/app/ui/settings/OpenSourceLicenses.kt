package com.genned.app.ui.settings

import androidx.annotation.RawRes
import com.genned.app.R

/** One attributed component shown on the open-source licenses screen. */
data class OpenSourceComponent(
    val name: String,
    val license: String,
    val copyright: String,
    val url: String,
    @RawRes val licenseText: Int,
)

/**
 * Everything the app ships that requires attribution: the libraries in the APK, the two
 * bundled detector models, and the CC-BY datasets the retrained photo model learned from
 * (internal-docs/MODEL.md "Accuracy round 5"). License texts are verbatim copies in
 * res/raw. When adding a dependency or model, add it here (OpenSourceLicensesTest checks the
 * bundled models are listed).
 */
object OpenSourceLicenses {
    private const val APACHE_2 = "Apache License 2.0"
    private const val MIT = "MIT License"
    private const val CC_BY_4 = "Creative Commons Attribution 4.0 International"

    val components: List<OpenSourceComponent> = listOf(
        OpenSourceComponent(
            name = "Dafilab/ai-image-detector (bundled AI-image detector model, as published and retrained)",
            license = APACHE_2,
            copyright = "Copyright Dafilab",
            url = "https://huggingface.co/Dafilab/ai-image-detector",
            licenseText = R.raw.license_apache_2_0,
        ),
        OpenSourceComponent(
            name = "Community Forensics ViT-S 224 (bundled AI-image detector model, as published and retrained)",
            license = MIT,
            copyright = "Copyright (c) 2025 Jeongsoo Park",
            url = "https://huggingface.co/OwensLab/commfor-model-224",
            licenseText = R.raw.license_mit_community_forensics,
        ),
        OpenSourceComponent(
            name = "ONNX Runtime",
            license = MIT,
            copyright = "Copyright (c) Microsoft Corporation",
            url = "https://github.com/microsoft/onnxruntime",
            licenseText = R.raw.license_mit_onnxruntime,
        ),
        OpenSourceComponent(
            name = "Android Jetpack (AndroidX Core, Activity, Lifecycle, Navigation, Room, " +
                "ExifInterface, SplashScreen)",
            license = APACHE_2,
            copyright = "Copyright The Android Open Source Project",
            url = "https://developer.android.com/jetpack/androidx",
            licenseText = R.raw.license_apache_2_0,
        ),
        OpenSourceComponent(
            name = "Jetpack Compose and Material Icons",
            license = APACHE_2,
            copyright = "Copyright The Android Open Source Project",
            url = "https://developer.android.com/jetpack/compose",
            licenseText = R.raw.license_apache_2_0,
        ),
        OpenSourceComponent(
            name = "Kotlin standard library, kotlinx.coroutines, kotlinx.serialization",
            license = APACHE_2,
            copyright = "Copyright JetBrains s.r.o. and Kotlin Programming Language contributors",
            url = "https://kotlinlang.org",
            licenseText = R.raw.license_apache_2_0,
        ),
        OpenSourceComponent(
            name = "c2pa-android and the C2PA Rust SDK (Content Credentials; MIT or Apache-2.0, used under Apache-2.0)",
            license = APACHE_2,
            copyright = "Copyright Adobe and contributors",
            url = "https://github.com/contentauth/c2pa-android",
            licenseText = R.raw.license_apache_2_0,
        ),
        OpenSourceComponent(
            name = "JNA (Java Native Access; LGPL-2.1 or Apache-2.0, used under Apache-2.0)",
            license = APACHE_2,
            copyright = "Copyright Timothy Wall and JNA contributors",
            url = "https://github.com/java-native-access/jna",
            licenseText = R.raw.license_apache_2_0,
        ),
        OpenSourceComponent(
            name = "OkHttp and Okio",
            license = APACHE_2,
            copyright = "Copyright Square, Inc.",
            url = "https://square.github.io/okhttp/",
            licenseText = R.raw.license_apache_2_0,
        ),
        OpenSourceComponent(
            name = "AndroidX AppCompat and Biometric, Material Components for Android",
            license = APACHE_2,
            copyright = "Copyright The Android Open Source Project, Google LLC",
            url = "https://github.com/material-components/material-components-android",
            licenseText = R.raw.license_apache_2_0,
        ),
        OpenSourceComponent(
            name = "C2PA Trust List (bundled certificate list, unmodified)",
            license = CC_BY_4,
            copyright = "Coalition for Content Provenance and Authenticity (C2PA)",
            url = "https://github.com/c2pa-org/conformance-public",
            licenseText = R.raw.license_cc_by_4_0,
        ),
        OpenSourceComponent(
            name = "Community Forensics training set (training data for the retrained photo model; " +
                "Park & Owens, CVPR 2025)",
            license = CC_BY_4,
            copyright = "Jeongsoo Park and Andrew Owens",
            url = "https://huggingface.co/datasets/OwensLab/CommunityForensics",
            licenseText = R.raw.license_cc_by_4_0,
        ),
        OpenSourceComponent(
            name = "FairFace (real face photos, training data for the retrained photo model; " +
                "Kärkkäinen & Joo, 2021)",
            license = CC_BY_4,
            copyright = "Kimmo Kärkkäinen and Jungseock Joo",
            url = "https://github.com/joojs/fairface",
            licenseText = R.raw.license_cc_by_4_0,
        ),
    )
}
