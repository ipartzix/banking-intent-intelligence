# app/messages.py

"""Reply text per intent. Keys are lowercase, matching CANON in app.py."""

MESSAGES = {
    "activate_my_card": "Let's get your card activated.",
    "age_limit": "I can explain the age requirements for an account.",
    "apple_pay_or_google_pay": "I can help with Apple Pay or Google Pay.",
    "atm_support": "I can help you find out where ATMs can be used.",
    "automatic_top_up": "I can help you set up automatic top-ups.",
    "balance_not_updated_after_bank_transfer": (
        "Your bank transfer may still be processing. Let's look into it."
    ),
    "balance_not_updated_after_cheque_or_cash_deposit": (
        "Cheque and cash deposits can take time to appear. Let's check."
    ),
    "beneficiary_not_allowed": (
        "I can help you work out why the beneficiary was refused."
    ),
    "cancel_transfer": "I can help you cancel that transfer.",
    "card_about_to_expire": "I can help you renew your expiring card.",
    "card_acceptance": "I can tell you where your card is accepted.",
    "card_arrival": "Your card is on its way. Here's how to track it.",
    "card_delivery_estimate": "I can give you an estimate for card delivery.",
    "card_linking": "I can help you link your card.",
    "card_not_working": "Sorry your card isn't working. Let's troubleshoot.",
    "card_payment_fee_charged": "I can explain the fee on your card payment.",
    "card_payment_not_recognised": (
        "Let's look at the card payment you don't recognise."
    ),
    "card_payment_wrong_exchange_rate": (
        "I can check the exchange rate applied to your card payment."
    ),
    "card_swallowed": "Sorry your card was swallowed. Here's what to do next.",
    "cash_withdrawal_charge": "I can explain the charge on your cash withdrawal.",
    "cash_withdrawal_not_recognised": (
        "Let's look at the cash withdrawal you don't recognise."
    ),
    "change_pin": "I can help you change your PIN.",
    "compromised_card": "Let's secure your card right away.",
    "contactless_not_working": "I can help fix contactless payments.",
    "country_support": "I can tell you which countries are supported.",
    "declined_card_payment": "I can help work out why the card payment was declined.",
    "declined_cash_withdrawal": "I can help work out why the withdrawal was declined.",
    "declined_transfer": "I can help work out why the transfer was declined.",
    "direct_debit_payment_not_recognised": (
        "Let's look at the direct debit you don't recognise."
    ),
    "disposable_card_limits": "I can explain disposable card limits.",
    "edit_personal_details": "I can help you update your personal details.",
    "exchange_charge": "I can explain the charges for currency exchange.",
    "exchange_rate": "I can tell you about exchange rates.",
    "exchange_via_app": "I can show you how to exchange currency in the app.",
    "extra_charge_on_statement": "Let's look into the extra charge on your statement.",
    "failed_transfer": "Sorry your transfer failed. Let's find out why.",
    "fiat_currency_support": "I can tell you which currencies are supported.",
    "get_disposable_virtual_card": "I can help you get a disposable virtual card.",
    "get_physical_card": "I can help you get a physical card.",
    "getting_spare_card": "I can help you get a spare card.",
    "getting_virtual_card": "I can help you get a virtual card.",
    "lost_or_stolen_card": "Sorry to hear that. Let's block your card now.",
    "lost_or_stolen_phone": "Let's secure your account after the lost phone.",
    "order_physical_card": "I can help you order a physical card.",
    "passcode_forgotten": "I can help you reset your passcode.",
    "pending_card_payment": "I can explain why the card payment is still pending.",
    "pending_cash_withdrawal": "I can explain why the withdrawal is still pending.",
    "pending_top_up": "I can explain why your top-up is still pending.",
    "pending_transfer": "I can explain why your transfer is still pending.",
    "pin_blocked": "I can help you unblock your PIN.",
    "receiving_money": "I can explain how to receive money.",
    "refund_not_showing_up": "Let's find out where your refund is.",
    "request_refund": "I can help you request a refund.",
    "reverted_card_payment?": "I can explain why the card payment was reverted.",
    "supported_cards_and_currencies": (
        "I can tell you which cards and currencies are supported."
    ),
    "terminate_account": "I can help you close your account.",
    "top_up_by_bank_transfer_charge": "I can explain bank transfer top-up charges.",
    "top_up_by_card_charge": "I can explain card top-up charges.",
    "top_up_by_cash_or_cheque": "I can explain how to top up by cash or cheque.",
    "top_up_failed": "Sorry your top-up failed. Let's find out why.",
    "top_up_limits": "I can tell you your top-up limits.",
    "top_up_reverted": "I can explain why your top-up was reverted.",
    "topping_up_by_card": "I can show you how to top up by card.",
    "transaction_charged_twice": "Let's look into the duplicate charge.",
    "transfer_fee_charged": "I can explain the fee on your transfer.",
    "transfer_into_account": "I can explain how to transfer money into your account.",
    "transfer_not_received_by_recipient": (
        "Let's find out why the recipient hasn't received the transfer."
    ),
    "transfer_timing": "I can tell you how long transfers usually take.",
    "unable_to_verify_identity": "I can help with identity verification problems.",
    "verify_my_identity": "I can walk you through verifying your identity.",
    "verify_source_of_funds": "I can explain how to verify your source of funds.",
    "verify_top_up": "I can help you verify your top-up.",
    "virtual_card_not_working": "I can help fix your virtual card.",
    "visa_or_mastercard": "I can tell you whether you get Visa or Mastercard.",
    "why_verify_identity": "I can explain why identity verification is needed.",
    "wrong_amount_of_cash_received": "Let's look into the wrong cash amount.",
    "wrong_exchange_rate_for_cash_withdrawal": (
        "I can check the exchange rate used for your withdrawal."
    ),
}
