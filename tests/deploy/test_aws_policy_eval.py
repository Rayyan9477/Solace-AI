"""WS-03.F8: the offline policy evaluator answers as IAM documents it, and refuses what it does not know (rule by rule)."""
import pytest

from tests.deploy.aws_policy_eval import decide

BUCKET = "arn:aws:s3:::example-bucket"


def _policy(*statements):
    return {"Version": "2012-10-17", "Statement": list(statements)}


def _allow(action="s3:GetObject", resource="*", **condition):
    return {"Effect": "Allow", "Action": action, "Resource": resource} | ({"Condition": condition["when"]} if condition else {})


def _deny(action="s3:GetObject", resource="*", **condition):
    return _allow(action, resource, **condition) | {"Effect": "Deny"}


def test_what_nobody_allows_is_an_implicit_deny():
    assert decide([], "s3:GetObject", BUCKET) == "implicitDeny"
    assert decide([_policy(_allow("s3:PutObject"))], "s3:GetObject", BUCKET) == "implicitDeny"


def test_one_allow_in_any_policy_is_enough_and_one_deny_wins():
    allow, deny = _policy(_allow()), _policy(_deny())
    assert decide([_policy(_allow("s3:PutObject")), allow], "s3:GetObject", BUCKET) == "allowed"
    assert decide([allow, deny], "s3:GetObject", BUCKET) == decide([deny, allow], "s3:GetObject", BUCKET) == "explicitDeny"


@pytest.mark.parametrize("pattern,action,hit", [
    ("s3:Get*", "s3:GetObject", True), ("s3:get*", "s3:GetObject", True), ("s3:Get?bject", "s3:GetObject", True),
    ("s3:*", "s3:GetObject", True), ("*", "s3:GetObject", True), ("s3:Get", "s3:GetObject", False),
    ("s3:GetObject", "s3:GetObjectVersion", False), ("s3.GetObject", "s3:GetObject", False)])
def test_actions_match_whole_and_without_regard_to_case(pattern, action, hit):
    assert (decide([_policy(_allow(pattern))], action, BUCKET) == "allowed") is hit


@pytest.mark.parametrize("pattern,arn,hit", [
    (f"{BUCKET}/*", f"{BUCKET}/a/b", True), (f"{BUCKET}/*", BUCKET, False),
    ("arn:aws:s3:::example-*backup-*/*", "arn:aws:s3:::example-two-backup-x/wal/1", True),
    ("arn:aws:s3:::Example-bucket", BUCKET, False),                             # a resource is compared with its case
    ("arn:aws:s3:::[e]xample-bucket", BUCKET, False),                           # brackets are no pattern of IAM
    ("arn:aws:s3:::example?bucket", BUCKET, True),
    # a star at the end of a segment may go beyond the colon, one inside a segment may not
    ("arn:aws:cloudwatch:us-east-1:1:alarm:x-*", "arn:aws:cloudwatch:us-east-1:1:alarm:x-a:b", True),
    ("arn:aws:iam::1:ro*le/x", "arn:aws:iam::1:ro:le/x", False),
    ("arn:aws:iam::1:role/x", "*", False), ("*", "*", True)])
def test_resources_match_as_iam_documents_it(pattern, arn, hit):
    assert (decide([_policy(_allow("x:Y", ["arn:aws:x:::none", pattern]))], "x:Y", arn) == "allowed") is hit


def test_a_policy_variable_is_filled_from_the_request():
    policies = [_policy(_allow("ssm:ResumeSession", "arn:aws:ssm:us-east-1:1:session/${aws:username}-*"))]
    own, other = (f"arn:aws:ssm:us-east-1:1:session/{who}-1" for who in ("someone", "another"))
    assert decide(policies, "ssm:ResumeSession", own, {"aws:username": "someone"}) == "allowed"
    assert decide(policies, "ssm:ResumeSession", other, {"aws:username": "someone"}) == "implicitDeny"
    assert decide(policies, "ssm:ResumeSession", own) == "implicitDeny"
    # a value is text, never a pattern of its own
    assert decide(policies, "ssm:ResumeSession", other, {"aws:username": "*"}) == "implicitDeny"


@pytest.mark.parametrize("when,context,holds", [
    ({"StringEquals": {"k": "a"}}, {"k": "a"}, True),
    ({"StringEquals": {"k": ["a", "b"]}}, {"k": "b"}, True),                    # one of the values
    ({"StringEquals": {"k": "a"}}, {"k": "A"}, False),
    ({"StringEquals": {"k": "a*"}}, {"k": "ab"}, False),                        # a star is only a star here
    ({"StringEquals": {"k": "a"}}, {}, False),
    ({"StringEquals": {"aws:ResourceTag/Project": "a"}}, {"AWS:resourcetag/project": "a"}, True),   # names have no case
    ({"StringEquals": {"k": "a", "l": "b"}}, {"k": "a"}, False),                # every key
    ({"StringEquals": {"k": "a"}, "StringLike": {"l": "b*"}}, {"k": "a", "l": "c"}, False),   # every operator
    ({"StringLike": {"k": "a*"}}, {"k": "ab"}, True),
    ({"StringEqualsIfExists": {"k": "a"}}, {}, True),
    ({"StringEqualsIfExists": {"k": "a"}}, {"k": "b"}, False),
    ({"Null": {"k": "true"}}, {}, True), ({"Null": {"k": "true"}}, {"k": "a"}, False),
    ({"Null": {"k": "false"}}, {"k": "a"}, True), ({"Null": {"k": "false"}}, {}, False),
    ({"ForAllValues:StringLike": {"k": ["a*", "b"]}}, {"k": ["ab", "b"]}, True),
    ({"ForAllValues:StringLike": {"k": ["a*", "b"]}}, {"k": ["ab", "c"]}, False),
    ({"ForAllValues:StringEquals": {"k": ["A"]}}, {}, True),                    # IAM: also true when the request has no value
    ({"ForAllValues:StringEquals": {"k": ["A"]}}, {"k": []}, True),
    ({"ForAllValues:StringEquals": {"k": ["A"]}}, {"k": "CNAME"}, False)])
def test_conditions(when, context, holds):
    assert (decide([_policy(_allow(when=when))], "s3:GetObject", BUCKET, context) == "allowed") is holds
    # a deny binds under the same condition
    denied = decide([_policy(_allow(), _deny(when=when))], "s3:GetObject", BUCKET, context) == "explicitDeny"
    assert denied is holds


def test_a_boundary_is_an_intersection_that_grants_nothing():
    allow, other = _policy(_allow()), _policy(_allow("s3:PutObject"))
    assert decide([allow], "s3:GetObject", BUCKET, boundary=allow) == "allowed"
    assert decide([allow], "s3:GetObject", BUCKET, boundary=other) == "implicitDeny"
    assert decide([], "s3:GetObject", BUCKET, boundary=allow) == "implicitDeny"
    assert decide([allow], "s3:GetObject", BUCKET, boundary=_policy(_allow(), _deny())) == "explicitDeny"
    assert decide([_policy(_deny())], "s3:GetObject", BUCKET, boundary=other) == "explicitDeny"


@pytest.mark.parametrize("statement", [
    {"Effect": "Allow", "NotAction": "s3:*", "Resource": "*"}, {"Effect": "Allow", "Action": "s3:*", "NotResource": "*"},
    {"Effect": "Allow", "Action": "s3:*", "Resource": "*", "Principal": "*"}, {"Effect": "allow", "Action": "s3:*", "Resource": "*"},
    {"Effect": "Allow", "Action": "s3:*"}, _allow(when={"IpAddress": {"aws:SourceIp": "192.0.2.1"}}),
    _allow(when={"ForAnyValue:StringEquals": {"k": "a"}}), _allow(when={"Null": {"k": "maybe"}}),
    _allow(when={"StringEquals": {"k": "${aws:username}"}})])
def test_what_the_evaluator_does_not_know_is_an_error_and_never_an_answer(statement):
    # also in a statement for another action: a gap must not stay hidden until somebody asks for it
    with pytest.raises(ValueError):
        decide([_policy(statement)], "ec2:RunInstances", "*")


def test_several_values_need_a_set_operator():
    with pytest.raises(ValueError):
        decide([_policy(_allow(when={"StringEquals": {"k": "a"}}))], "s3:GetObject", BUCKET, {"k": ["a", "b"]})


@pytest.mark.parametrize("action,resource", [("s3:Get*", BUCKET), ("GetObject", BUCKET), ("s3:GetObject", "example-bucket")])
def test_a_request_names_one_action_and_one_resource(action, resource):
    with pytest.raises(ValueError):
        decide([_policy(_allow("*"))], action, resource)
