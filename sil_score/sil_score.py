import numpy as np
import matplotlib.pyplot as plt

from sklearn.metrics import silhouette_samples
from sklearn.metrics.pairwise import euclidean_distances

from matplotlib.lines import Line2D
from matplotlib.colors import hsv_to_rgb
from matplotlib.ticker import FormatStrFormatter

from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d
from scipy.stats import gaussian_kde

def sil_samples(X, labels, approximation=False, centers=None):
    """
    Compute silhouette coefficients for individual samples.
    Supports both exact silhouette computation and a faster centroid-based approximation using Euclidean distances.

    Parameters
    ----------
    X : array-like of shape (n_samples, n_features)
        Input data.

    labels : array-like of shape (n_samples,)
        Cluster labels for each sample.

    approximation : bool, default=False
        If False, compute exact silhouette coefficients using pairwise distances between samples.
        If True, compute approximate silhouette coefficients using distances to cluster centroids.

    centers : array-like of shape (n_clusters, n_features), optional
        Cluster centers used in approximate mode.
        If None, centers are computed from X and labels.
        When provided in approximate mode, cluster labels must be consecutive integers from 0 to n_clusters - 1, and centers must follow the corresponding label order.
        Ignored in exact mode.

    Returns
    -------
    silhouette_scores : ndarray of shape (n_samples,)
        Silhouette coefficient for each sample, ranging from -1 to 1.
        Samples belonging to singleton clusters receive a score of 0 when the computation is valid.

    Notes
    -----
    Exact computation delegates to scikit-learn's silhouette_samples.
    Approximate computation replaces mean intra-cluster and inter-cluster distances with distances to cluster centroids.
    The approximate silhouette is not mathematically identical to the classical silhouette coefficient.
    Exact computation requires between 2 and n_samples - 1 clusters.
    Approximate computation requires at least 2 clusters.
    """
    # Ensure arrays
    X = np.asarray(X)
    labels = np.asarray(labels)
    if X.ndim != 2:
        raise ValueError("X must be a 2D array of shape (n_samples, n_features).")
    if labels.ndim != 1 or labels.shape[0] != X.shape[0]:
        raise ValueError("labels must be a 1D array of length n_samples.")

    unique_labels, inv = np.unique(labels, return_inverse=True)
    k = unique_labels.size
    if k < 2:
        raise ValueError("Silhouette computation requires at least 2 clusters.")

    # Exact silhouette scores
    if approximation == False:
        silhouette_scores = silhouette_samples(X, labels=labels)
        return silhouette_scores

    # Centroid-based approximate silhouette scores
    n_samples, n_features = X.shape

    if centers is None:
        centers = np.array([X[inv == i].mean(axis=0) for i in range(k)], dtype=float)
    else:
        centers = np.asarray(centers, dtype=float)
        if centers.ndim != 2 or centers.shape[1] != n_features:
            raise ValueError(f"centers must have shape (k, d) with d={n_features}.")
        if centers.shape[0] != k:
            raise ValueError(f"centers.shape[0] must equal number of clusters k={k}.")
        if not np.array_equal(unique_labels, np.arange(k)):
            raise ValueError("When passing ndarray centers, labels must be dense 0..k-1.")

    # Squared distances to all centroids
    D_sq = euclidean_distances(X, centers, squared=True)

    # a(i): distance to own centroid
    a = np.sqrt(np.maximum(D_sq[np.arange(n_samples), inv], 0.0))

    # b(i): distance to nearest other centroid
    D_sq[np.arange(n_samples), inv] = np.inf
    b = np.sqrt(np.min(D_sq, axis=1))

    # Silhouette per point
    denom = np.maximum(np.maximum(a, b), 1e-12)
    s_point = (b - a) / denom

    # Singleton clusters -> silhouette = 0
    counts = np.bincount(inv, minlength=k).astype(int)
    s_point[counts[inv] < 2] = 0.0

    silhouette_scores = np.clip(s_point, -1.0, 1.0)

    return silhouette_scores

def sil_score(X, labels, approximation=False, centers=None, agg="micro"):
    """
    Compute micro-averaged, macro-averaged, or both silhouette scores.
    Supports both exact and centroid-based approximate silhouette computation.

    Parameters
    ----------
    X : array-like of shape (n_samples, n_features)
        Input data.

    labels : array-like of shape (n_samples,)
        Cluster labels for each sample.

    approximation : bool, default=False
        If False, use exact silhouette coefficients.
        If True, use centroid-based approximate silhouette coefficients.

    centers : array-like of shape (n_clusters, n_features), optional
        Cluster centers used in approximate mode.
        If None, centers are computed from X and labels.
        When provided in approximate mode, cluster labels must be consecutive integers from 0 to n_clusters - 1, and centers must follow the corresponding label order.
        Ignored in exact mode.

    agg : {"micro", "macro", "both"}, default="micro"
        Aggregation method:
        - "micro": Compute the mean silhouette coefficient across all samples, giving equal weight to each sample.
        - "macro": Compute the mean silhouette coefficient within each cluster and then average across clusters, giving equal weight to each cluster.
        - "both": Return both micro-averaged and macro-averaged silhouette scores.

    Returns
    -------
    score : float or tuple of float
        Micro-averaged or macro-averaged silhouette score.
        If agg="both", return a tuple (micro, macro).
        Each score ranges from -1 to 1.

    Notes
    -----
    Sample-level silhouette coefficients are computed only once, regardless of the aggregation method.
    Cluster-level aggregation uses NumPy's bincount to avoid repeated boolean masking.
    Micro and macro scores may differ when clusters have unequal sizes.

    See Also
    --------
    sil_samples : Compute silhouette coefficients for individual samples.
    """
    # Validate aggregation method
    if agg not in ("micro", "macro", "both"):
       raise ValueError("agg must be 'micro', 'macro', or 'both'.")

    # Compute sample-level silhouette scores once
    silhouette_scores = sil_samples(
        X,
        labels,
        approximation=approximation,
        centers=centers,
    )

    # Micro-averaged silhouette
    if agg == "micro":
       return float(np.mean(silhouette_scores))

    # Compute cluster-level mean silhouette scores
    labels = np.asarray(labels)
    _, inv = np.unique(labels, return_inverse=True) # Map original cluster labels to consecutive integers (0, ..., k-1)
    counts = np.bincount(inv) # Count the number of samples in each cluster
    sums = np.bincount(inv, weights=silhouette_scores) # Sum silhouette scores per cluster without repeated boolean masking
    cluster_scores = sums / counts # Compute the mean silhouette score of each cluster

    # Macro-averaged silhouette (equal weight for each cluster)
    if agg == "macro":
       return float(np.mean(cluster_scores))

    # Return both micro and macro silhouette scores
    return float(np.mean(silhouette_scores)), float(np.mean(cluster_scores))

def sil_cluster_scores(silhouette_scores, labels):
    """
    Compute the mean silhouette coefficient for each cluster.

    Parameters
    ----------
    silhouette_scores : array-like of shape (n_samples,)
        Precomputed exact or approximate silhouette coefficients.

    labels : array-like of shape (n_samples,)
        Cluster labels for each sample.

    Returns
    -------
    cluster_scores : dict
        Dictionary mapping each original cluster label to its mean silhouette coefficient.

    Notes
    -----
    Original cluster labels are preserved.
    Cluster-level aggregation uses NumPy's bincount to avoid repeated boolean masking.
    No silhouette coefficients or distances are recomputed.

    See Also
    --------
    sil_samples : Compute silhouette coefficients for individual samples.
    sil_score : Compute micro-averaged or macro-averaged silhouette scores.
    """
    # Ensure arrays
    silhouette_scores = np.asarray(silhouette_scores)
    labels = np.asarray(labels)

    # Validate inputs
    if silhouette_scores.ndim != 1:
        raise ValueError("silhouette_scores must be a 1D array.")

    if labels.ndim != 1 or labels.shape[0] != silhouette_scores.shape[0]:
        raise ValueError("labels must be a 1D array of length n_samples.")

    if silhouette_scores.size == 0:
        raise ValueError("silhouette_scores must not be empty.")

    # Preserve original cluster labels
    unique_labels, inv = np.unique(labels, return_inverse=True)

    # Compute cluster-level mean silhouette scores
    counts = np.bincount(inv)
    sums = np.bincount(inv, weights=silhouette_scores)
    cluster_scores = sums / counts

    # Map original cluster labels to their mean silhouette scores
    return dict(zip(unique_labels.tolist(), cluster_scores.tolist()))

def sil_approximation_report(X, labels, centers=None, return_samples=False):
    """
    Compare exact silhouette scores with centroid-based approximate scores.

    Parameters
    ----------
    X : array-like of shape (n_samples, n_features)
        Input data.

    labels : array-like of shape (n_samples,)
        Cluster labels for each sample.

    centers : array-like of shape (n_clusters, n_features), optional
        Cluster centers used for the approximate silhouette computation.
        If None, centers are computed from X and labels.

    return_samples : bool, default=False
        If True, include exact scores, approximate scores, and errors
        in the returned dictionary.

    Returns
    -------
    report : dict
        Dictionary with correlation and error metrics.
    """
    exact_scores = sil_samples(X, labels, approximation=False)
    approximate_scores = sil_samples(
        X,
        labels,
        approximation=True,
        centers=centers,
    )

    errors = approximate_scores - exact_scores
    absolute_errors = np.abs(errors)
    squared_errors = errors ** 2

    if np.std(exact_scores) == 0 or np.std(approximate_scores) == 0:
        correlation = np.nan
    else:
        correlation = float(np.corrcoef(exact_scores, approximate_scores)[0, 1])

    report = {
        "correlation": correlation,
        "mean_absolute_error": float(np.mean(absolute_errors)),
        "mean_squared_error": float(np.mean(squared_errors)),
        "root_mean_squared_error": float(np.sqrt(np.mean(squared_errors))),
        "max_absolute_error": float(np.max(absolute_errors)),
        "mean_error": float(np.mean(errors)),
        "mean_exact_score": float(np.mean(exact_scores)),
        "mean_approximate_score": float(np.mean(approximate_scores)),
        "n_samples": int(len(exact_scores)),
    }

    if return_samples:
        report["exact_scores"] = exact_scores
        report["approximate_scores"] = approximate_scores
        report["errors"] = errors
        report["absolute_errors"] = absolute_errors

    return report

def sil_plot(
    silhouette_scores,
    labels,
    ax=None,
    smooth=False,
    distribution=False,
):
    """
    Visualize the distribution of silhouette coefficients across clusters.

    Parameters
    ----------
    silhouette_scores : array-like of shape (n_samples,)
        Precomputed exact or approximate silhouette coefficients.

    labels : array-like of shape (n_samples,)
        Cluster labels for each sample.

    ax : matplotlib.axes.Axes, optional
        Axes on which to draw the silhouette distribution.
        If None, a complete silhouette analysis figure is created.

    smooth : bool, default=False
        If False, shape-preserving cubic interpolation is applied
        directly to the original silhouette coefficients.

        If True, adaptive Gaussian smoothing is applied before
        interpolation to produce visually smoother profiles.

        Smoothing affects only the displayed profiles and does
        not modify the original coefficients or their statistics.

    distribution : bool, default=False
        If True, an additional panel containing a normalized
        histogram and a Gaussian kernel density estimate (KDE)
        of all silhouette coefficients is displayed below the
        cluster distributions.

        Negative coefficients are displayed in red, whereas
        non-negative coefficients are displayed in blue.

        The distribution panel is computed from the original
        silhouette coefficients, independently of smoothing.

        This option requires ax=None.

    Returns
    -------
    ax : matplotlib.axes.Axes
        Axes containing the main silhouette distribution.

    Notes
    -----
    Original cluster labels are preserved.
    Cluster heights are proportional to cluster sizes.
    Silhouette coefficients are sorted within each cluster.

    Shape-preserving cubic interpolation is used exclusively
    for visual rendering.

    When smoothing is enabled, the displayed profiles preserve
    the original coefficient range, sample signs and monotonicity,
    but may differ from the empirical distributions.

    All statistics are computed from the original, unsmoothed
    silhouette coefficients.

    Positive and negative silhouette regions are rendered
    with continuous, closed contours.

    Cluster colors are generated dynamically using a golden-ratio
    sequence in HSV color space, without a predefined palette size.

    Cluster labels, sizes and mean silhouette coefficients
    are displayed in color-coordinated annotation boxes.

    Negative silhouette coefficients are highlighted separately.
    Negative percentages are computed relative to each cluster.

    Micro and macro averages are displayed as reference lines.

    The standalone figure includes a compact horizontal header
    containing the title and summary statistics.

    The optional distribution panel uses a single normalized
    histogram and a single Gaussian KDE for all coefficients.

    The KDE is evaluated within the valid silhouette interval
    [-1, 1] and is omitted for degenerate distributions.

    No silhouette coefficients or distances are recomputed.
    """

    # Ensure arrays
    silhouette_scores = np.asarray(silhouette_scores, dtype=float)
    labels = np.asarray(labels)

    # Validate inputs
    if silhouette_scores.ndim != 1:
        raise ValueError("silhouette_scores must be a 1D array.")

    if labels.ndim != 1 or labels.size != silhouette_scores.size:
        raise ValueError("labels must be a 1D array of length n_samples.")

    if silhouette_scores.size == 0:
        raise ValueError("silhouette_scores must not be empty.")

    if not np.all(np.isfinite(silhouette_scores)):
        raise ValueError("silhouette_scores must contain finite values.")

    if np.any(np.abs(silhouette_scores) > 1):
        raise ValueError("Silhouette coefficients must be within [-1, 1].")

    if not isinstance(smooth, (bool, np.bool_)):
        raise ValueError("smooth must be a boolean.")

    if not isinstance(distribution, (bool, np.bool_)):
        raise ValueError("distribution must be a boolean.")

    if distribution and ax is not None:
        raise ValueError("distribution=True requires ax=None.")

    # Encode cluster labels
    unique_labels, inv = np.unique(labels, return_inverse=True)

    n_samples = silhouette_scores.size
    n_clusters = unique_labels.size

    # Compute cluster-level statistics
    counts = np.bincount(inv)
    sums = np.bincount(inv, weights=silhouette_scores)
    cluster_means = sums / counts

    negative_counts = np.bincount(
        inv,
        weights=(silhouette_scores < 0),
    )

    negative_ratios = 100 * negative_counts / counts

    micro_score = float(np.mean(silhouette_scores))
    macro_score = float(np.mean(cluster_means))
    negative_ratio = 100 * np.mean(silhouette_scores < 0)

    # Sort coefficients within each cluster
    order = np.lexsort((silhouette_scores, inv))

    cluster_groups = np.split(
        silhouette_scores[order],
        np.cumsum(counts)[:-1],
    )

    # Fixed visual identity
    background = "#FFFFFF"
    ink = "#101828"
    secondary = "#475467"
    muted = "#667085"
    border = "#E4E7EC"
    grid = "#F0F1F3"

    micro_color = "#101828"
    macro_color = "#991B1B"

    negative_color = "#F09A9A"
    negative_edge = "#B42318"

    # Fixed distribution colors
    distribution_positive_color = "#8EAFD9"
    distribution_positive_edge = "#315F9C"

    # Scientific typography
    font_family = "cmr10"

    # Reference line styling
    reference_linestyle = (0, (5, 4))
    reference_linewidth = 1.8

    # Contour line widths
    positive_linewidth = 1.15
    negative_linewidth = 1.05

    # Smoothing strength relative to cluster size
    smoothing_strength = 0.040

    # ==================================================
    # DYNAMIC SCIENTIFIC COLOR PALETTE
    # ==================================================

    # Golden-ratio conjugate for deterministic hue spacing
    golden_ratio = (np.sqrt(5) - 1) / 2

    # Generate hues for an arbitrary number of clusters
    hues = (
        0.60 + golden_ratio * np.arange(n_clusters)
    ) % 1.0

    # Maintain consistent saturation and brightness
    saturations = np.full(n_clusters, 0.58)
    brightness = np.full(n_clusters, 0.72)

    # Construct HSV colors
    hsv_colors = np.column_stack(
        (
            hues,
            saturations,
            brightness,
        )
    )

    # Convert the dynamically generated palette to RGB
    colors = hsv_to_rgb(hsv_colors)

    # ==================================================
    # FIGURE LAYOUT
    # ==================================================

    standalone = ax is None
    ax_distribution = None

    if standalone:

        base_height = max(8, 3.8 + 0.85 * n_clusters)

        if distribution:

            # Extend the figure without compressing the main panel
            distribution_height = 2.5
            panel_spacing = 0.65

            fig_height = (
                base_height
                + distribution_height
                + panel_spacing
            )

            fig = plt.figure(
                figsize=(14, fig_height),
                dpi=220,
                facecolor=background,
            )

            # Preserve the physical height of the original plot
            main_height = (
                base_height
                - 1.35
                - 0.11 * base_height
            )

            main_bottom = (
                fig_height
                - 1.35
                - main_height
            ) / fig_height

            # Create the original silhouette panel
            ax = fig.add_axes(
                [
                    0.065,
                    main_bottom,
                    0.705,
                    main_height / fig_height,
                ]
            )

            # Create an aligned distribution panel
            ax_distribution = fig.add_axes(
                [
                    0.065,
                    0.11 * base_height / fig_height,
                    0.705,
                    distribution_height / fig_height,
                ],
                sharex=ax,
            )

        else:

            # Preserve the original figure layout
            fig_height = base_height

            fig, ax = plt.subplots(
                figsize=(14, fig_height),
                dpi=220,
                facecolor=background,
            )

            fig.subplots_adjust(
                left=0.065,
                right=0.77,
                bottom=0.11,
                top=1 - 1.35 / fig_height,
            )

    else:

        fig = ax.figure

    ax.set_facecolor(background)

    # Define cluster positions
    gap = max(1, int(0.25 * n_samples / n_clusters))

    y_lower = gap

    # ==================================================
    # CLUSTER DISTRIBUTIONS
    # ==================================================

    for i, (label, scores) in enumerate(
        zip(unique_labels, cluster_groups)
    ):

        size = scores.size
        y_upper = y_lower + size
        y_center = (y_lower + y_upper) / 2

        # Retrieve the dynamically generated RGB color
        rgb = colors[i]

        # Create coordinated fill and contour colors
        fill_color = 0.78 * rgb + 0.22
        edge_color = 0.78 * rgb

        # Create subtle annotation box colors
        box_facecolor = 0.065 * rgb + 0.935
        box_edgecolor = 0.35 * rgb + 0.65

        # Apply optional adaptive Gaussian smoothing
        if smooth and size >= 5:

            sigma = max(
                1.0,
                smoothing_strength * size,
            )

            profile_scores = gaussian_filter1d(
                scores,
                sigma=sigma,
                mode="nearest",
            )

            # Preserve the sign of negative coefficients
            profile_scores[scores < 0] = np.minimum(
                profile_scores[scores < 0],
                scores[scores < 0] * 0.01,
            )

            # Preserve the sign of positive coefficients
            profile_scores[scores > 0] = np.maximum(
                profile_scores[scores > 0],
                scores[scores > 0] * 0.01,
            )

            # Preserve zero coefficients
            profile_scores[scores == 0] = 0.0

            # Preserve the original minimum and maximum
            profile_scores[0] = scores[0]
            profile_scores[-1] = scores[-1]

            # Preserve monotonicity
            profile_scores = np.maximum.accumulate(
                profile_scores
            )

            # Preserve the original coefficient range
            profile_scores = np.clip(
                profile_scores,
                scores[0],
                scores[-1],
            )

        else:

            # Use original coefficients without Gaussian smoothing
            profile_scores = scores

        # Position samples at interval centers
        y = y_lower + np.arange(size) + 0.5

        # Preserve the full cluster height
        y = np.concatenate(
            ([y_lower], y, [y_upper])
        )

        values = np.concatenate(
            (
                [profile_scores[0]],
                profile_scores,
                [profile_scores[-1]],
            )
        )

        # Generate a high-resolution shape-preserving profile
        if size > 1:

            interpolator = PchipInterpolator(
                y,
                values,
            )

            resolution = min(
                max(2000, size * 12),
                16000,
            )

            y_smooth = np.unique(
                np.concatenate(
                    (
                        y,
                        np.linspace(
                            y_lower,
                            y_upper,
                            resolution,
                        ),
                    )
                )
            )

            values_smooth = interpolator(y_smooth)

            # Protect against floating-point boundary errors
            values_smooth = np.clip(
                values_smooth,
                scores[0],
                scores[-1],
            )

        else:

            y_smooth = y
            values_smooth = values

        # Insert the zero crossing for clean color separation
        crossing = np.flatnonzero(
            (values_smooth[:-1] < 0)
            & (values_smooth[1:] > 0)
        )

        if crossing.size:

            j = crossing[0]

            zero_y = y_smooth[j] + (
                -values_smooth[j]
                / (
                    values_smooth[j + 1]
                    - values_smooth[j]
                )
            ) * (
                y_smooth[j + 1] - y_smooth[j]
            )

            y_smooth = np.insert(
                y_smooth,
                j + 1,
                zero_y,
            )

            values_smooth = np.insert(
                values_smooth,
                j + 1,
                0.0,
            )

        # Identify positive and negative regions
        positive_mask = values_smooth >= 0
        negative_mask = values_smooth <= 0

        # ==================================================
        # POSITIVE SILHOUETTE REGION
        # ==================================================

        if np.any(values_smooth > 0):

            positive_y = y_smooth[positive_mask]
            positive_values = values_smooth[positive_mask]

            # Draw the positive fill
            ax.fill_betweenx(
                positive_y,
                0,
                positive_values,
                facecolor=fill_color,
                alpha=1.0,
                linewidth=0,
                antialiased=True,
                zorder=3,
            )

            # Construct a continuous closed positive contour
            positive_contour_x = np.concatenate(
                (
                    [0.0],
                    positive_values,
                    [0.0, 0.0],
                )
            )

            positive_contour_y = np.concatenate(
                (
                    [positive_y[0]],
                    positive_y,
                    [positive_y[-1], positive_y[0]],
                )
            )

            # Draw the complete positive contour
            ax.plot(
                positive_contour_x,
                positive_contour_y,
                color=edge_color,
                linewidth=positive_linewidth,
                solid_capstyle="round",
                solid_joinstyle="round",
                antialiased=True,
                zorder=4,
            )

        # ==================================================
        # NEGATIVE SILHOUETTE REGION
        # ==================================================

        if np.any(values_smooth < 0):

            negative_y = y_smooth[negative_mask]
            negative_values = values_smooth[negative_mask]

            # Draw the negative fill
            ax.fill_betweenx(
                negative_y,
                0,
                negative_values,
                facecolor=negative_color,
                alpha=0.90,
                linewidth=0,
                antialiased=True,
                zorder=3,
            )

            # Construct a continuous closed negative contour
            negative_contour_x = np.concatenate(
                (
                    [0.0],
                    negative_values,
                    [0.0, 0.0],
                )
            )

            negative_contour_y = np.concatenate(
                (
                    [negative_y[0]],
                    negative_y,
                    [negative_y[-1], negative_y[0]],
                )
            )

            # Draw the complete negative contour
            ax.plot(
                negative_contour_x,
                negative_contour_y,
                color=negative_edge,
                linewidth=negative_linewidth,
                solid_capstyle="round",
                solid_joinstyle="round",
                antialiased=True,
                zorder=4,
            )

        # Represent clusters containing only zero coefficients
        if not np.any(values_smooth != 0):

            ax.plot(
                [0.0, 0.0],
                [y_lower, y_upper],
                color=edge_color,
                linewidth=positive_linewidth,
                solid_capstyle="round",
                antialiased=True,
                zorder=4,
            )

        # ==================================================
        # NEGATIVE PERCENTAGE ANNOTATION
        # ==================================================

        if negative_counts[i] > 0:

            annotation_x = scores[0] / 2

            percentage = negative_ratios[i]

            percentage_text = (
                "<0.1%"
                if percentage < 0.1
                else f"{percentage:.1f}%"
            )

            ax.annotate(
                percentage_text,
                xy=(annotation_x, y_lower),
                xytext=(0, 5),
                textcoords="offset points",
                fontfamily=font_family,
                fontsize=10,
                fontweight="bold",
                color=negative_edge,
                ha="center",
                va="bottom",
                annotation_clip=False,
                zorder=9,
            )

        # ==================================================
        # CLUSTER INFORMATION BOX
        # ==================================================

        # Determine a safe annotation anchor beside the profile
        annotation_x = max(0.0, float(scores[-1]))

        # Construct a compact comma-separated annotation
        annotation_text = (
            f"Cluster {label}, "
            f"n = {size:,}, "
            f"Mean = {cluster_means[i]:.3f}"
        )

        # Annotate cluster information inside a coordinated box
        ax.annotate(
            annotation_text,
            xy=(annotation_x, y_center),
            xytext=(26, 0),
            textcoords="offset points",
            fontfamily=font_family,
            fontsize=9.5,
            fontweight="bold",
            color=edge_color,
            ha="left",
            va="center",
            annotation_clip=False,
            bbox=dict(
                boxstyle="round,pad=0.55,rounding_size=0.25",
                facecolor=box_facecolor,
                edgecolor=box_edgecolor,
                linewidth=0.8,
                alpha=1.0,
            ),
            zorder=9,
        )

        # Advance to the next cluster
        y_lower = y_upper + gap

    # ==================================================
    # REFERENCE LINES
    # ==================================================

    # Draw the zero reference line
    ax.axvline(
        0,
        color="#98A2B3",
        linewidth=1.0,
        zorder=2,
    )

    # Draw the micro average reference
    ax.axvline(
        micro_score,
        color=micro_color,
        linewidth=reference_linewidth,
        linestyle=reference_linestyle,
        zorder=6,
    )

    # Draw the macro average reference
    ax.axvline(
        macro_score,
        color=macro_color,
        linewidth=reference_linewidth,
        linestyle=reference_linestyle,
        zorder=7,
    )

    # ==================================================
    # AXIS CONFIGURATION
    # ==================================================

    ax.set_xlim(-1, 1)
    ax.set_ylim(y_lower, 0)

    ax.set_yticks([])
    ax.set_xticks(np.linspace(-1, 1, 9))

    ax.xaxis.set_major_formatter(
        FormatStrFormatter("%.2f")
    )

    ax.set_xlabel(
        "Silhouette coefficient",
        fontfamily=font_family,
        fontsize=12,
        color=secondary,
        labelpad=13,
    )

    ax.tick_params(
        axis="both",
        length=0,
        pad=10,
        colors=muted,
        labelsize=10,
    )

    # Apply scientific typography to tick labels
    for tick_label in ax.get_xticklabels():

        tick_label.set_fontfamily(font_family)

    # Configure a subtle background grid
    ax.set_axisbelow(True)

    ax.grid(
        axis="x",
        color=grid,
        linewidth=0.6,
    )

    ax.grid(axis="y", visible=False)

    # Configure axis borders
    for spine in ax.spines.values():
        spine.set_visible(False)

    ax.spines["bottom"].set_visible(True)
    ax.spines["bottom"].set_color(border)

    # ==================================================
    # REFERENCE LINE LEGEND
    # ==================================================

    handles = [
        Line2D(
            [0], [0],
            color=micro_color,
            linewidth=reference_linewidth,
            linestyle=reference_linestyle,
            label=f"Micro  {micro_score:.3f}",
        ),
        Line2D(
            [0], [0],
            color=macro_color,
            linewidth=reference_linewidth,
            linestyle=reference_linestyle,
            label=f"Macro  {macro_score:.3f}",
        ),
    ]

    # Shared legend styling
    legend_kwargs = dict(
        handles=handles,
        ncol=2,
        frameon=False,
        prop={
            "family": font_family,
            "size": 10,
        },
        labelcolor=secondary,
        handlelength=3,
        columnspacing=2.5,
        borderaxespad=0,
    )

    if standalone:

        # Position the legend below the header divider
        ax.legend(
            loc="upper right",
            bbox_to_anchor=(
                0.77,
                1 - 0.98 / fig_height,
            ),
            bbox_transform=fig.transFigure,
            **legend_kwargs,
        )

    else:

        # Position the legend relative to externally provided axes
        ax.legend(
            loc="lower right",
            bbox_to_anchor=(1, 1.015),
            **legend_kwargs,
        )

    # ==================================================
    # OVERALL SILHOUETTE DISTRIBUTION
    # ==================================================

    if distribution:

        ax_distribution.set_facecolor(background)

        # Use a shared horizontal axis
        ax.set_xlabel("")
        ax.tick_params(axis="x", labelbottom=False)

        # Determine an adaptive number of histogram bins
        q25, q75 = np.percentile(
            silhouette_scores,
            [25, 75],
        )

        iqr = q75 - q25

        # Apply the Freedman-Diaconis rule
        if iqr > 0:

            bin_width = (
                2 * iqr / np.cbrt(n_samples)
            )

            # Limit the resolution before integer conversion
            n_bins = int(
                np.clip(
                    np.ceil(2 / max(bin_width, 1e-12)),
                    24,
                    100,
                )
            )

        else:

            # Use a stable fallback for degenerate distributions
            n_bins = int(
                np.clip(
                    np.sqrt(n_samples),
                    24,
                    100,
                )
            )

        # Ensure that zero is an exact histogram boundary
        if n_bins % 2 != 0:

            n_bins += 1

        bin_edges = np.linspace(
            -1,
            1,
            n_bins + 1,
        )

        bin_edges[n_bins // 2] = 0.0

        # Compute a single normalized histogram
        histogram, bin_edges = np.histogram(
            silhouette_scores,
            bins=bin_edges,
            density=True,
        )

        bin_widths = np.diff(bin_edges)

        bin_centers = (
            bin_edges[:-1]
            + bin_edges[1:]
        ) / 2

        # Assign colors according to the coefficient sign
        histogram_colors = [
            negative_color
            if center < 0
            else distribution_positive_color
            for center in bin_centers
        ]

        histogram_edges = [
            negative_edge
            if center < 0
            else distribution_positive_edge
            for center in bin_centers
        ]

        # Draw the normalized histogram
        ax_distribution.bar(
            bin_centers,
            histogram,
            width=0.92 * bin_widths,
            color=histogram_colors,
            edgecolor=histogram_edges,
            linewidth=0.55,
            alpha=0.65,
            align="center",
            zorder=3,
        )

        # ==================================================
        # KERNEL DENSITY ESTIMATION
        # ==================================================

        kde_available = False

        # Avoid singular covariance for constant distributions
        if (
            n_samples > 1
            and np.ptp(silhouette_scores) > 1e-12
        ):

            try:

                # Estimate a single density for all coefficients
                kde = gaussian_kde(
                    silhouette_scores,
                    bw_method="scott",
                )

                # Evaluate the density over the valid interval
                density_x = np.linspace(
                    -1,
                    1,
                    1001,
                )

                density_y = kde(density_x)

                kde_available = np.all(
                    np.isfinite(density_y)
                )

            except (np.linalg.LinAlgError, ValueError):

                kde_available = False

        if kde_available:

            # Separate the continuous density by sign
            density_negative = density_x <= 0
            density_positive = density_x >= 0

            # Draw a subtle negative density fill
            ax_distribution.fill_between(
                density_x[density_negative],
                0,
                density_y[density_negative],
                color=negative_color,
                alpha=0.12,
                linewidth=0,
                zorder=2,
            )

            # Draw a subtle positive density fill
            ax_distribution.fill_between(
                density_x[density_positive],
                0,
                density_y[density_positive],
                color=distribution_positive_color,
                alpha=0.12,
                linewidth=0,
                zorder=2,
            )

            # Draw the negative KDE curve
            ax_distribution.plot(
                density_x[density_negative],
                density_y[density_negative],
                color=negative_edge,
                linewidth=2.0,
                solid_capstyle="round",
                solid_joinstyle="round",
                antialiased=True,
                zorder=5,
            )

            # Draw the positive KDE curve
            ax_distribution.plot(
                density_x[density_positive],
                density_y[density_positive],
                color=distribution_positive_edge,
                linewidth=2.0,
                solid_capstyle="round",
                solid_joinstyle="round",
                antialiased=True,
                zorder=5,
            )

        # ==================================================
        # DISTRIBUTION REFERENCE LINES
        # ==================================================

        # Draw the zero reference line
        ax_distribution.axvline(
            0,
            color="#98A2B3",
            linewidth=1.0,
            zorder=4,
        )

        # Draw the micro average reference
        ax_distribution.axvline(
            micro_score,
            color=micro_color,
            linewidth=reference_linewidth,
            linestyle=reference_linestyle,
            zorder=6,
        )

        # Draw the macro average reference
        ax_distribution.axvline(
            macro_score,
            color=macro_color,
            linewidth=reference_linewidth,
            linestyle=reference_linestyle,
            zorder=7,
        )

        # ==================================================
        # DISTRIBUTION AXIS CONFIGURATION
        # ==================================================

        ax_distribution.set_xlim(-1, 1)
        ax_distribution.set_ylim(bottom=0)

        ax_distribution.set_xticks(
            np.linspace(-1, 1, 9)
        )

        ax_distribution.xaxis.set_major_formatter(
            FormatStrFormatter("%.2f")
        )

        # Add a compact panel title
        ax_distribution.set_title(
            "Overall Silhouette Distribution",
            loc="left",
            fontfamily=font_family,
            fontsize=14,
            fontweight="bold",
            color=ink,
            pad=15,
        )

        # Describe the displayed density estimates
        distribution_subtitle = (
            "Histogram and kernel density estimate"
            if kde_available
            else "Histogram, KDE unavailable"
        )

        ax_distribution.text(
            1.0,
            1.045,
            distribution_subtitle,
            transform=ax_distribution.transAxes,
            fontfamily=font_family,
            fontsize=9,
            fontstyle="italic",
            color=muted,
            ha="right",
            va="bottom",
        )

        # Configure axis labels
        ax_distribution.set_xlabel(
            "Silhouette coefficient",
            fontfamily=font_family,
            fontsize=12,
            color=secondary,
            labelpad=13,
        )

        ax_distribution.set_ylabel(
            "Density",
            fontfamily=font_family,
            fontsize=11,
            color=secondary,
            labelpad=10,
        )

        # Configure tick appearance
        ax_distribution.tick_params(
            axis="both",
            length=0,
            pad=10,
            colors=muted,
            labelsize=10,
        )

        # Apply scientific typography to tick labels
        for tick_label in (
            ax_distribution.get_xticklabels()
            + ax_distribution.get_yticklabels()
        ):

            tick_label.set_fontfamily(font_family)

        # Apply scientific typography to scientific notation
        ax_distribution.yaxis.get_offset_text().set_fontfamily(
            font_family
        )

        # Configure subtle background grids
        ax_distribution.set_axisbelow(True)

        ax_distribution.grid(
            axis="both",
            color=grid,
            linewidth=0.6,
        )

        # Configure axis borders
        for spine in ax_distribution.spines.values():

            spine.set_visible(False)

        ax_distribution.spines["bottom"].set_visible(True)
        ax_distribution.spines["bottom"].set_color(border)

        # ==================================================
        # DISTRIBUTION LEGEND
        # ==================================================

        distribution_handles = [
            Line2D(
                [0], [0],
                marker="s",
                linestyle="none",
                markersize=7,
                markerfacecolor=distribution_positive_color,
                markeredgecolor=distribution_positive_edge,
                label="Non-negative coefficients",
            ),
            Line2D(
                [0], [0],
                marker="s",
                linestyle="none",
                markersize=7,
                markerfacecolor=negative_color,
                markeredgecolor=negative_edge,
                label="Negative coefficients",
            ),
        ]

        if kde_available:

            distribution_handles.append(
                Line2D(
                    [0], [0],
                    color=secondary,
                    linewidth=2.0,
                    label="Kernel density estimate",
                )
            )

        # Position the legend in the available right margin
        ax_distribution.legend(
            handles=distribution_handles,
            loc="center left",
            bbox_to_anchor=(1.035, 0.5),
            frameon=False,
            prop={
                "family": font_family,
                "size": 9,
            },
            labelcolor=secondary,
            handlelength=1.8,
            labelspacing=1.2,
            borderaxespad=0,
        )

    # ==================================================
    # COMPACT HORIZONTAL HEADER
    # ==================================================

    if standalone:

        # Compact section heading on the left
        fig.text(
            0.055,
            1 - 0.25 / fig_height,
            "CLUSTER VALIDATION  /  SILHOUETTE",
            fontfamily=font_family,
            fontsize=7.5,
            fontweight="bold",
            color=muted,
            va="top",
        )

        # Main title on the left
        fig.text(
            0.055,
            1 - 0.46 / fig_height,
            "Silhouette Analysis",
            fontfamily=font_family,
            fontsize=23,
            fontweight="bold",
            color=ink,
            va="top",
        )

        # Summary metrics on the right
        metrics = [
            (
                "MICRO AVERAGE",
                f"{micro_score:.3f}",
                micro_color,
            ),
            (
                "MACRO AVERAGE",
                f"{macro_score:.3f}",
                macro_color,
            ),
            (
                "NEGATIVE SAMPLES",
                f"{negative_ratio:.1f}%",
                negative_edge,
            ),
            (
                "CLUSTERS",
                f"{n_clusters:,}",
                ink,
            ),
            (
                "SAMPLES",
                f"{n_samples:,}",
                ink,
            ),
        ]

        # Distribute metrics across the right side of the header
        positions = np.linspace(
            0.39,
            0.91,
            len(metrics),
        )

        for x, (name, value, color) in zip(
            positions,
            metrics,
        ):

            # Compact metric label
            fig.text(
                x,
                1 - 0.28 / fig_height,
                name,
                fontfamily=font_family,
                fontsize=7.5,
                fontweight="bold",
                color=muted,
                ha="center",
                va="top",
            )

            # Adapt metric value size for long numerical values
            value_fontsize = min(
                18,
                18 * 8 / max(8, len(value)),
            )

            # Compact metric value
            fig.text(
                x,
                1 - 0.48 / fig_height,
                value,
                fontfamily=font_family,
                fontsize=value_fontsize,
                fontweight="bold",
                color=color,
                ha="center",
                va="top",
            )

        # Header divider above the reference line legend
        fig.add_artist(
            Line2D(
                [0.055, 0.95],
                [1 - 0.85 / fig_height] * 2,
                transform=fig.transFigure,
                color=border,
                linewidth=0.8,
            )
        )

        # Describe the displayed profiles
        footer_text = (
            "Smoothed profiles, Cluster height proportional to sample count"
            if smooth
            else "Cluster height proportional to sample count"
        )

        fig.text(
            0.95,
            0.025,
            footer_text,
            fontfamily=font_family,
            fontsize=9,
            fontstyle="italic",
            color=muted,
            ha="right",
        )

    else:

        # Add a compact title for externally provided axes
        title = (
            "Silhouette Analysis (smoothed profiles)"
            if smooth
            else "Silhouette Analysis"
        )

        ax.set_title(
            title,
            loc="left",
            fontfamily=font_family,
            fontsize=17,
            fontweight="bold",
            color=ink,
            pad=30,
        )

    return ax
