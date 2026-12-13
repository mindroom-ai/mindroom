# Deployment-managed desktop pairing

A linked deployment operator can opt an ordinary configured agent into desktop pairing for specific same-server humans.
This changes eligibility to pair, not authority to talk to the agent, permission to control a computer, or an existing pairing.
The computer owner's consent and Stop, disconnect, and Revoke controls remain independent.
The applied deployment policy, not provisioning discovery, decides if a new setup, pending claim, confirmation, or rotation is allowed alongside normal agent access.
The public homeserver requires the linked owner or an explicit share; generated and personal agent ownership stays stricter, and custom homeservers retain their existing behavior.
A missing public owner is not open access: reconnect the installation to restore owner identity.

## Wire contract

`PUT /v1/local-mindroom/desktop-pairing-shares` uses the paired installation headers and replaces the entire installation snapshot, including an empty `shares` list to clear it.
Each entry includes the short-lived agent OpenID proof minted for the dedicated audience `https://mindroom.chat/local-mindroom/desktop-pairing-shares`.

```json
{"shares":[{"user_id":"@mindroom_lark_ab12cd34:mindroom.chat","openid_token":"example-proof","recipients":["@guest:mindroom.chat"]}]}
```

Proof establishes the exact Matrix subject, separately from human login, and is never stored.
A linked installation must also own the namespace (or have an explicit plain-ID exemption).
The service verifies a bounded batch before replacing the snapshot atomically, then expires discovery if the running deployment stops renewing it.
Discovery is never a substitute for a fresh check at pairing time.

For the authenticated guest, `GET /v1/local-mindroom/connections` can include:

```json
{
  "desktop_pairing_shares": [
    {"user_id":"@mindroom_lark_ab12cd34:mindroom.chat","agent_name":"lark","namespace":"ab12cd34"},
    {"user_id":"@mindroom_wren:mindroom.chat","agent_name":"wren","namespace":""}
  ],
  "desktop_pairing_grants": ["@mindroom_wren:mindroom.chat"]
}
```

The structured field is recipient-specific, never conveys ownership, and does not disclose other recipients, operators, or foreign connections.
An empty namespace explicitly describes a plain ID; the compatibility field contains only plain IDs.
Deploy provisioning first, then the matching Chat and deployment backend with sharing configured.
Verify the new structured response privately as the intended recipient before removing any deprecated plain-ID grant file entry; the old field alone does not demonstrate publication or runtime permission.
