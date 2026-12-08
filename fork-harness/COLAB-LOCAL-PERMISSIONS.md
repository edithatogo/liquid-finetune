# Colab public API: local permission check, 7 December 2026

This is a Mac-side read-only check for TPU-04. It did not dispatch GitHub
Actions or allocate a runtime. The existing local user ADC had the full
Colab OAuth scope and no stored quota project. The configured default
project was tested only as a comparison; it is not an approved research
project. Its billing was off.

| Check                                                                   | Observed result                                                                                                       |
| ----------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------- |
| Consumer Colab subscription and runtime specs GETs, no quota header     | Both HTTP 403 `SERVICE_DISABLED`                                                                                      |
| Same calls with the configured default project in `x-goog-user-project` | Both HTTP 403 `USER_PROJECT_DENIED`                                                                                   |
| Project IAM permission test using the same ADC                          | HTTP 200; none of `serviceusage.services.use`, `serviceusage.services.get` or `serviceusage.services.enable` returned |
| Service Usage status GET using the same ADC                             | HTTP 403 `AUTH_PERMISSION_DENIED`                                                                                     |

This reproduces the no-header failure in
[the existing CI diagnostic](https://github.com/edithatogo/liquid-finetune/actions/runs/47781771644)
and identifies a separate project-permission barrier for the local ADC.
Neither response says billing is required. The API did not return the
subscription tier or v5e1 eligibility. Eligibility would not prove live
capacity, and this does not explain the earlier legacy provisioning 502s.

On the approved existing project, first verify the ADC principal's
`serviceusage.services.use` permission and have an authorised project
administrator verify or enable only the Colab API if needed. Leave billing
off. Then repeat the two GETs with a request-level quota header, retaining
only status, recognised error reason and eligibility. This separates
permission and API enablement from any later, explicit billing error.
Do not rotate the GitHub secret or rewrite local ADC just to run this test.
No IAM, billing, API, credential, or runtime settings were changed.

Official references: [subscription](https://developers.google.com/colab/api/reference/rest/v1beta/TopLevel/getSubscription),
[runtime specs](https://developers.google.com/colab/api/reference/rest/v1beta/runtimespecs/list),
[quota project](https://docs.cloud.google.com/docs/quotas/set-quota-project),
[permission test](https://cloud.google.com/resource-manager/reference/rest/v1/projects/testIamPermissions).

## Follow-up: public API access verified with billing off

The owner authorised selecting an existing project without billing. A
different project already granted the local Colab principal
`serviceusage.services.use`; no IAM change was needed. The consumer Colab
API was enabled there, and billing was verified off and unlinked both
before and after enablement. With only the per-request quota header, both
read-only endpoints returned HTTP 200, and the runtime-spec list marked
a v5e option eligible. No project identifier, subscription details or
credential material is recorded here.

This verifies local public API access without Cloud billing; it does not
verify live TPU capacity, allocation, training, or GitHub Actions use.
No credential settings, GitHub secrets, or runtime state were changed.
