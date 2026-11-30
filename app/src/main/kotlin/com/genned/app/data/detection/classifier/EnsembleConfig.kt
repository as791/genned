package com.genned.app.data.detection.classifier

import kotlin.math.exp

/**
 * How the bundled detectors are combined. Photos and video each use their own pair of
 * model files (see internal-docs/MODEL.md "Accuracy round 4", "Accuracy round 5" and
 * "Accuracy rounds 6 and 7"):
 * - **photos:** both models retrained (`ai-image-detector.onnx`, accuracy round 5, train
 *   run 46099676741; `commfor-224.onnx`, accuracy round 4, train run 43083106402;
 *   open-weights generators only). They read phone photos and newer generators better but
 *   are worse on video;
 * - **video:** both models with their published weights (`ai-image-detector-video.onnx`,
 *   `commfor-224-video.onnx`), unchanged.
 *
 * Each path has its own constants, fit by tools/ensemble_calibrate.py on the exact files
 * the app bundles:
 *
 *     zd = (primaryGap - MEAN_PRIMARY) / STD_PRIMARY,  zc = (cfLogit - MEAN_CF) / STD_CF
 *     photo:  s = (1 - WEIGHT_CF) * zd + WEIGHT_CF * zc,  P(ai) = sigmoid(SLOPE * s + INTERCEPT)
 *     video:  s = (zd + zc) / 2,  P(ai) = sigmoid(SLOPE * mean(s over frames) + INTERCEPT)
 *
 * Photos lean on the Community Forensics model (60%), the harder of the two to fool with a
 * universal adversarial pattern (accuracy round 7); video frames weigh both equally.
 *
 * Each standardization is fit on photo scores of that path's own files (label-free); the
 * video calibration is fit separately because video frames look different to both models.
 * The Python mirror is
 * tools/evaluate.py APP_ENSEMBLE (photos) and APP_VIDEO_ENSEMBLE.
 */
object EnsembleConfig {
    const val DISPLAY_NAME = "${ModelConfig.DISPLAY_NAME} + ${CommunityForensicsConfig.DISPLAY_NAME} (ensemble)"

    /**
     * Photos, with both retrained models. Standardization from Ensemble build run 46192508383
     * (accuracy round 5); weight, slope and intercept from Ensemble build run 46441223118
     * (accuracy round 7, branch model-assets-r7-w60), refit on the same model files.
     */
    object Photo {
        const val MEAN_PRIMARY = 0.42378
        const val STD_PRIMARY = 3.73688
        const val MEAN_CF = -1.48263
        const val STD_CF = 6.01668
        /** Share of the photo score from the Community Forensics model; the rest is the bundled model's. */
        const val WEIGHT_CF = 0.6
        const val SLOPE = 3.69439
        const val INTERCEPT = 0.32211
    }

    /** Video, with both published models: Ensemble build run 36196623887. */
    object Video {
        const val MEAN_PRIMARY = -0.38708
        const val STD_PRIMARY = 8.00114
        const val MEAN_CF = -3.96926
        const val STD_CF = 4.37424
        const val SLOPE = 3.49213
        const val INTERCEPT = -1.85881
    }

    /** The photo ensemble's uncalibrated score. */
    fun combinePhoto(primaryGap: Double, communityForensicsLogit: Double): Double =
        (1.0 - Photo.WEIGHT_CF) * ((primaryGap - Photo.MEAN_PRIMARY) / Photo.STD_PRIMARY) +
            Photo.WEIGHT_CF * ((communityForensicsLogit - Photo.MEAN_CF) / Photo.STD_CF)

    /** The video ensemble's uncalibrated score for one frame. */
    fun combineVideo(primaryGap: Double, communityForensicsLogit: Double): Double =
        ((primaryGap - Video.MEAN_PRIMARY) / Video.STD_PRIMARY +
            (communityForensicsLogit - Video.MEAN_CF) / Video.STD_CF) / 2.0

    fun photoProbability(combined: Double): Float = sigmoid(Photo.SLOPE * combined + Photo.INTERCEPT)

    fun videoProbability(meanCombined: Double): Float = sigmoid(Video.SLOPE * meanCombined + Video.INTERCEPT)

    private fun sigmoid(x: Double): Float = (1.0 / (1.0 + exp(-x))).toFloat().coerceIn(0f, 1f)
}
