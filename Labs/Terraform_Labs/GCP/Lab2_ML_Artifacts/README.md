# Terraform Lab 2 (GCP): ML Model Artifact Infrastructure

Builds on the [GCP Beginner Lab](../Lab1_Beginner/README.md). Instead of a generic VM and bucket, this lab provisions a small, realistic piece of ML infrastructure: a versioned **model artifacts bucket**, a **least-privilege service account**, and a **model server VM** that pulls the model from the bucket when it boots.

## What it builds

```
                      terraform apply
                            │
        ┌───────────────────┼─────────────────────────┐
        ▼                   ▼                         ▼
 ┌──────────────┐   ┌────────────────┐      ┌──────────────────┐
 │ GCS bucket   │   │ Service account│      │ VM: model-server │
 │ <project>-   │◄──│ model-server-sa│◄─────│ e2-micro, Deb 12 │
 │ model-       │   │                │ runs │                  │
 │ artifacts    │   │ objectViewer   │  as  │ startup.sh:      │
 │              │   │ on THIS bucket │      │ download model → │
 │ model/       │   │ only           │      │ /opt/model/      │
 │  model.json  │   └────────────────┘      └──────────────────┘
 └──────────────┘
  versioning on, old versions deleted after 30 days, public access blocked
```

| Resource | Purpose |
|---|---|
| `google_storage_bucket.models` | Stores model files. Versioning keeps old models for rollback; a lifecycle rule deletes them 30 days after they are replaced. |
| `google_service_account.model_server` | Identity for the VM. |
| `google_storage_bucket_iam_member.model_server_read` | Grants that identity **read-only** access to **this bucket only**. No project-level roles. |
| `google_storage_bucket_object.model` | Uploads `model/model.json`. Re-uploads automatically when the local file changes (MD5 tracked). |
| `google_compute_instance.model_server` | Runs as the service account above and downloads the model at boot via `startup.sh`. |

`model/model.json` is a toy linear model (made-up weights). The lab is about delivering artifacts, not training.

## Files

| File | Contents |
|---|---|
| `versions.tf` | Terraform `>= 1.5`, Google provider `~> 8.0` |
| `variables.tf` | `project_id` (required), `region`, `zone`, `bucket_name` (optional) |
| `main.tf` | All resources |
| `outputs.tf` | Bucket URL, model URI, VM IP, VM identity, SSH command |
| `startup.sh` | Boot script, rendered with `templatefile()` |
| `terraform.tfvars.example` | Copy to `terraform.tfvars` |
| `model/model.json` | Sample model artifact |
| `.terraform.lock.hcl` | Pins the exact provider version |

## Prerequisites

- Terraform `>= 1.5` and the Google Cloud CLI.
- A GCP project with billing enabled.
- These APIs enabled:
  ```bash
  gcloud services enable compute.googleapis.com iam.googleapis.com storage.googleapis.com --project <PROJECT_ID>
  ```
- Credentials for an identity with **Editor** on the project, either:
  - a service account key (as in Lab 1):
    ```bash
    export GOOGLE_APPLICATION_CREDENTIALS=/path/to/key.json        # bash
    $env:GOOGLE_APPLICATION_CREDENTIALS = "C:\path\to\key.json"    # PowerShell
    ```
  - or your own user: `gcloud auth application-default login`

## Run

```bash
cp terraform.tfvars.example terraform.tfvars   # then set project_id
terraform init
terraform plan -out tfplan    # expect: Plan: 5 to add, 0 to change, 0 to destroy
terraform apply tfplan
terraform output
```

Saving the plan (`-out tfplan`) guarantees `apply` does exactly what you reviewed.

## Verify

**1. The VM downloaded the model at boot.** Wait about a minute after `apply`, then:
```bash
gcloud compute instances get-serial-port-output model-server --zone us-central1-a | grep model-download
```
Expected:
```
model-download: OK gs://<project>-model-artifacts/model/model.json -> /opt/model
```

**2. Least privilege: the VM can read but not write.** SSH in using the `ssh_command` output, then:
```bash
cat /opt/model/model.json                                   # works
gcloud storage ls gs://<project>-model-artifacts/model/     # works
echo test > evil.txt
gcloud storage cp evil.txt gs://<project>-model-artifacts/  # fails
```
Expected for the last command:
```
ERROR: ... model-server-sa@... does not have storage.objects.create access ...
```

**3. The service account has no project-wide roles.**
```bash
gcloud projects get-iam-policy <PROJECT_ID> \
  --flatten="bindings[].members" \
  --filter="bindings.members:model-server-sa" \
  --format="value(bindings.role)"
```
Expected: no output.

**4. (Optional) Ship a new model version.** Change `"version": "1"` to `"2"` in `model/model.json`, then run `terraform plan`. Only the bucket object changes; the VM, bucket and IAM are untouched. After `apply`, the previous version is still kept:
```bash
gcloud storage ls -a gs://<project>-model-artifacts/model/   # two generations listed
```

## Destroy

```bash
terraform destroy
```
This removes all 5 resources. `force_destroy = true` on the bucket lets it be deleted even though it holds files (lab convenience; don't use it in production).

If you used `gcloud compute ssh`, it added your public SSH key to the project's metadata. To remove it, go to Compute Engine → Metadata → SSH Keys in the console.

## Changes from Lab 1

**Fixes to the original lab**
- `f1-micro` → `e2-micro`. Only `e2-micro` is free tier.
- `debian-11` → `debian-12`. Debian 11 is end-of-life.
- Fixed the missing closing quote on `zone` in the Lab 1 Part 3 snippet.
- Documented enabling the Compute Engine API, which Lab 1 omits but `apply` needs.

**Additions**
- **Project structure**: the single `main.tf` is split into `versions.tf`, `variables.tf`, `main.tf` and `outputs.tf`.
- **No hardcoded project**: inputs come from variables and `terraform.tfvars`, so anyone can run it in their own project.
- **Version pinning**: `required_version`, `~> 8.0` provider constraint, and a committed lock file.
- **Least privilege**: the VM uses a dedicated service account with bucket-scoped read access, instead of a project-wide Editor or the default compute account.
- **Bucket hardening**: versioning, a lifecycle cleanup rule, uniform bucket-level access, and public access prevention.
- **Resource wiring**: references between resources (`google_storage_bucket.models.name` and similar) and `templatefile()` pass values into the boot script; `depends_on` ensures the permission exists before the VM boots.
- **Outputs** so results are visible without opening the console.
- **Safety**: `.gitignore` for state, tfvars and keys; `.gitattributes` keeps `startup.sh` on LF line endings.
